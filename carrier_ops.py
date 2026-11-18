"""Still-photo operations; no video, training, or external notification."""
import base64
import io
import time

import numpy as np

import db
from embedder import decode_image, validate_registration_pair, prototype_from_embeddings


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


def register_photos(raw_photos, model, protection, *, flight_no='', display_name='', different_angles_confirmed=False):
    if len(raw_photos)!=2:
        from embedder import ImageValidationError
        raise ImageValidationError('Registration requires exactly two photos',code='two_photos_required')
    images=[];started=time.perf_counter()
    try:
        for raw in raw_photos:images.append(_decode(raw,protection))
        pair=validate_registration_pair(images,different_angles_confirmed=different_angles_confirmed)
        vectors=[model.embed(image.image) for image in images]
        prototype=prototype_from_embeddings([result.vector for result in vectors])
        record=db.register_carrier_record(flight_no,prototype,model.metadata,
            [image.metadata() for image in images],display_name=display_name,
            thumbnail=_thumbnail(images[0].image),different_angles_confirmed=True)
        return {'success':True,**record,'image_count':2,'used_frames':2,'rejected_frames':0,
            'dimension':128,'model_version':model.metadata['model_version'],
            'angle_validation':pair,'timings_ms':{'decode_ms':sum(i.decode_ms for i in images),
                'per_image':[r.timings_ms for r in vectors],
                'total_ms':(time.perf_counter()-started)*1000},
            'development_only':True,'note':'서로 다른 각도 확인은 사용자 입력이며 자동 시점 검증이 아닙니다.'}
    finally:
        for image in images:image.close()


def search_photo(raw_photo,model,protection,policy,*,target_carrier_id=None):
    started=time.perf_counter()
    with _decode(raw_photo,protection) as image:
        if target_carrier_id is not None:
            target=db.get_carrier(target_carrier_id,model.metadata,include_embeddings=False)
            if target is None:raise LookupError('알림 대상 캐리어가 없습니다.')
            if not target['compatible_model']:raise ValueError('알림 대상은 현재 모델로 사진 2장을 재등록해야 합니다.')
        snapshot=db.get_gallery_snapshot(model.metadata)
        embedded=model.embed(image.image) if snapshot['carriers'] else None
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
