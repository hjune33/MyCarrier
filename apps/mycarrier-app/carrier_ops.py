"""Still-photo operations; no video, training, or external notification."""
import base64
import io
import time

import numpy as np

import db
from embedder import decode_image, validate_registration_pair, prototype_from_embeddings


def _embedding(model, image, scheduler=None):
    if scheduler is None:
        return model.embed(image)
    # The worker owns its copy even if a waiting HTTP request times out.
    owned = image.copy()
    def infer():
        try:
            return model.embed(owned)
        finally:
            owned.close()
    return scheduler.run(infer)


def _roi_inputs(images, specs):
    from carrier_service.roi import prepare_roi
    from embedder import ImageValidationError
    if specs is not None and (not isinstance(specs, list) or len(specs) != len(images)):
        raise ImageValidationError('Each photo requires an ROI', code='invalid_roi')
    prepared, metadata = [], []
    try:
        for image, spec in zip(images, specs):
            crop, roi = prepare_roi(image, spec)
            prepared.append(crop)
            metadata.append({**image.metadata(), 'roi': roi})
        if len(metadata) > 1 and any(len({item['roi'][key] for item in metadata}) != len(metadata)
                                    for key in ('crop_pixel_sha256', 'input_pixel_sha256')):
            raise ImageValidationError('Registration crops are duplicates', code='duplicate_registration_photos')
        return prepared, metadata
    except BaseException:
        for crop in prepared:
            crop.close()
        raise


def roi_gallery(snapshot, enabled):
    from registration_policy import gallery_compatible
    def compatible(record):
        if enabled:
            return gallery_compatible(record)
        images = record.get('image_metadata')
        return isinstance(images,list) and len(images)==2 and all('roi' not in image for image in images)
    selected = [record for record in snapshot['carriers'] if compatible(record)]
    return {**snapshot, 'carriers': selected,
            'excluded_carriers': snapshot['excluded_carriers'] + [
                {'carrier_id': r['carrier_id'], 'reason': 'roi_policy_incompatible'}
                for r in snapshot['carriers'] if not compatible(r)]}


def _decode(raw, protection):
    return decode_image(raw, forbidden_raw_sha256=protection.forbidden_raw_sha256,
                         forbidden_pixel_sha256=protection.forbidden_pixel_sha256)


def _thumbnail(image):
    copy=image.copy()
    try:
        copy.thumbnail((200,200));copy.info.clear()
        buffer=io.BytesIO();copy.save(buffer,format='JPEG',quality=80)
        return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')
    finally:copy.close()


def register_photos(raw_photos, model, protection, *, flight_no='', display_name='', different_angles_confirmed=False,
                    rois=None, scheduler=None, views=None):
    if len(raw_photos)==5:
        return register_five_photos(raw_photos,model,protection,flight_no=flight_no,display_name=display_name,
            different_angles_confirmed=different_angles_confirmed,rois=rois,scheduler=scheduler,views=views)
    if len(raw_photos)!=2:
        from embedder import ImageValidationError
        raise ImageValidationError('Registration requires exactly two photos',code='two_photos_required')
    images=[];prepared=[];started=time.perf_counter()
    try:
        for raw in raw_photos:images.append(_decode(raw,protection))
        pair=validate_registration_pair(images,different_angles_confirmed=different_angles_confirmed)
        if rois is not None:
            prepared, metadata = _roi_inputs(images, rois)
        else:
            metadata = [image.metadata() for image in images]
        inputs = prepared if rois is not None else [image.image for image in images]
        vectors=[_embedding(model, image, scheduler) for image in inputs]
        prototype=prototype_from_embeddings([result.vector for result in vectors])
        record=db.register_carrier_record(flight_no,prototype,model.metadata,
            metadata,display_name=display_name,
            thumbnail=_thumbnail(inputs[0]),different_angles_confirmed=True)
        return {'success':True,**record,'image_count':2,'used_frames':2,'rejected_frames':0,
            'dimension':128,'model_version':model.metadata['model_version'],
            'angle_validation':pair,'timings_ms':{'decode_ms':sum(i.decode_ms for i in images),
                'per_image':[r.timings_ms for r in vectors],
                'total_ms':(time.perf_counter()-started)*1000},
            'development_only':True,'note':'서로 다른 각도 확인은 사용자 입력이며 자동 시점 검증이 아닙니다.'}
    finally:
        for image in prepared:image.close()
        for image in images:image.close()


def register_five_photos(raw_photos, model, protection, *, flight_no='', display_name='',
                         different_angles_confirmed=False, rois=None, scheduler=None, views=None):
    from registration_policy import PHOTO_VERSION, VIEWS
    from guided_registration import mean_five
    from embedder import ImageValidationError
    if views != list(VIEWS):
        raise ImageValidationError('정면·측면·후면·상단·하단 순서의 사진 5장을 확인해주세요.',code='five_views_required')
    if different_angles_confirmed is not True:
        raise ImageValidationError('같은 캐리어의 다섯 방향 사진인지 확인해주세요.',code='five_views_confirmation_required')
    if not isinstance(rois,list) or len(rois)!=5:
        raise ImageValidationError('다섯 사진의 캐리어 영역을 모두 확인해주세요.',code='invalid_roi')
    images=[];prepared=[];started=time.perf_counter()
    try:
        for raw in raw_photos: images.append(_decode(raw,protection))
        if any(len({getattr(image,key) for image in images})!=5 for key in ('raw_sha256','pixel_sha256')):
            raise ImageValidationError('서로 다른 방향의 사진 5장을 선택해주세요.',code='duplicate_registration_photos')
        prepared,metadata=_roi_inputs(images,rois)
        for view,item in zip(VIEWS,metadata):
            item.update(view=view,registration_policy=PHOTO_VERSION,camera_angle_automatically_verified=False,
                        region_source='user_confirmed_photo_roi')
        vectors=[_embedding(model,image,scheduler) for image in prepared]
        prototype=mean_five([result.vector for result in vectors])
        record=db.register_carrier_record(flight_no,prototype,model.metadata,metadata,
            display_name=display_name,thumbnail=_thumbnail(prepared[0]),different_angles_confirmed=True,
            original_photos=raw_photos)
        return {'success':True,**record,'image_count':5,'used_frames':5,'rejected_frames':0,
            'dimension':128,'model_version':model.metadata['model_version'],'registration_policy':PHOTO_VERSION,
            'camera_angle_automatically_verified':False,'development_only':True,
            'timings_ms':{'total_ms':(time.perf_counter()-started)*1000,'per_image':[r.timings_ms for r in vectors]},
            'note':'방향과 같은 캐리어 확인은 사용자 입력이며 자동 각도 판별은 아닙니다.'}
    finally:
        for image in prepared: image.close()
        for image in images: image.close()


def search_photo(raw_photo,model,protection,policy,*,target_carrier_id=None,roi=None,scheduler=None):
    started=time.perf_counter()
    with _decode(raw_photo,protection) as image:
        if target_carrier_id is not None:
            target=db.get_carrier(target_carrier_id,model.metadata,include_embeddings=False)
            if target is None:raise LookupError('알림 대상 캐리어가 없습니다.')
            if not target['compatible_model']:raise ValueError('알림 대상은 현재 모델로 사진 2장을 재등록해야 합니다.')
        snapshot=db.get_gallery_snapshot(model.metadata)
        snapshot=roi_gallery(snapshot, roi is not None)
        if target_carrier_id is not None and target_carrier_id not in {r['carrier_id'] for r in snapshot['carriers']}:
            raise ValueError('선택한 캐리어와 검색 사진의 등록 방식이 다릅니다. 사진을 다시 등록해주세요.')
        prepared=[]
        try:
            if roi is not None:
                prepared, _ = _roi_inputs([image], [roi])
            embedded=_embedding(model, prepared[0] if prepared else image.image, scheduler) if snapshot['carriers'] else None
        finally:
            for crop in prepared:crop.close()
        query=embedded.vector if embedded is not None else np.eye(1,128,dtype=np.float32)[0]
        decision=policy.decide(query,snapshot['carriers'],target_carrier_id=target_carrier_id)
        search_id=db.store_search_decision(decision['top1_id'],decision['accepted'],
            model.metadata['model_version'],snapshot['gallery_version'],decision['notification_recommended'],
            decision['reason'],similarity=decision['similarity'],target_carrier_id=target_carrier_id)
        return {'success':True,**decision,'search_id':search_id,
            'model_version':model.metadata['model_version'],
            'preprocessing_sha256':model.metadata['preprocessing_sha256'],
            'gallery_version':snapshot['gallery_version'],
            'excluded_legacy_or_incompatible_count':len(snapshot['excluded_carriers']),
            'threshold_policy':policy.metadata,'push_sent':False,
            'timings_ms':{'decode_ms':image.decode_ms,
                **(embedded.timings_ms if embedded is not None else
                   {'queue_wait_ms':0.,'preprocessing_ms':0.,'inference_ms':0.}),
                'request_total_ms':(time.perf_counter()-started)*1000}}
