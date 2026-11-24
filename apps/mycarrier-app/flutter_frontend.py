"""Serve only a Flutter web build and metadata-only live notification history."""
from pathlib import Path

from fastapi import HTTPException
from fastapi.staticfiles import StaticFiles

import db
from live_routes import _event_status


def install_flutter_frontend(api, folder=None):
    index = None
    if folder is not None:
        root = Path(folder).expanduser().resolve(strict=True)
        # Fail closed if a source checkout or arbitrary folder is supplied.
        required = ('index.html', 'flutter_bootstrap.js', 'main.dart.js', 'assets/AssetManifest.bin')
        if not root.is_dir() or any(not (root / name).is_file() for name in required):
            raise ValueError('Supply a completed Flutter web build, not a source or model folder')
        forbidden = {'.pt', '.pth', '.safetensors', '.npz', '.sqlite3', '.db', '.pem', '.key', '.dart', '.py', '.map'}
        for path in root.rglob('*'):
            if path.is_symlink() or path.is_file() and (path.suffix.lower() in forbidden or path.name.startswith('.')):
                raise ValueError('Flutter public build contains a private or source file')
        api.mount('/static/app', StaticFiles(directory=root), name='flutter-web')
        index = root / 'index.html'

    @api.get('/notifications')
    def notifications():
        snapshot = db.get_gallery_snapshot(api.state.model.metadata)
        thumbnails = {row['carrier_id']: row.get('thumbnail')
                      for row in db.get_carriers(api.state.model.metadata, include_embeddings=False)}
        result = []
        for session in api.state.live_store.list_sessions()[:100]:
            session_id = session['session_id']
            latest = api.state.live_store.latest_event_id(session_id)
            for event in api.state.live_store.events(session_id, after=max(0, latest - 100), limit=100):
                value = _event_status(event, api.state.model.metadata, snapshot, latest)
                allowed = {'event_id', 'session_id', 'carrier_id', 'similarity', 'created_at',
                           'is_stale', 'replayed', 'notification_recommended', 'push_sent',
                           'confirmation_count', 'gallery_version', 'model_version'}
                result.append({key: val for key, val in value.items() if key in allowed}
                              | {'thumbnail': thumbnails.get(event['carrier_id'])})
        return sorted(result, key=lambda row: row['event_id'], reverse=True)[:100]

    return index
