"""Loopback-only synthetic UI fixture. Never loads Last2 or research media.

The deliberately public test password is not a deployment credential. Do not
expose this fixture through a tunnel: all detections and embeddings are fake.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'apps/mycarrier-app'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8035)
    parser.add_argument('--directory', type=Path,
                        default=ROOT / 'service-data/live-ui-fixture-2026-11-23')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    # These settings affect this fixture process only. Its DB is separate from
    # the real model service and the historical Phase11/12 artifacts.
    os.environ['MYCARRIER_DB_PATH'] = str(args.directory / 'gallery.sqlite3')
    os.environ['MYCARRIER_LIVE_ENABLED'] = '0'
    sys.path[:0] = [str(ROOT), str(ROOT / 'services'), str(APP)]
    api_tests = load('live_ui_fixture_api_tests', APP / 'tests/test_api.py')
    live_tests = load('live_ui_fixture_live_tests', APP / 'tests/test_live.py')
    from carrier_service.protection import ProtectedImagePolicy
    from PIL import Image, ImageDraw
    import uvicorn

    for name, color, shift in [('front.png', (205, 32, 24), 0),
                               ('side.png', (224, 42, 30), 8),
                               ('query.png', (216, 24, 16), 4)]:
        path = args.directory / name
        if not path.exists():
            with Image.new('RGB', (192, 192), (240, 240, 240)) as image:
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle((36 + shift, 35, 149, 151), radius=10,
                                       fill=color, outline=(70, 35, 30), width=3)
                draw.rectangle((75, 23, 111, 35), outline=(55, 55, 55), width=4)
                draw.line((62 + shift, 50, 62 + shift, 140), fill=(150, 20, 15), width=3)
                draw.line((95, 50, 95, 140), fill=(150, 20, 15), width=3)
                draw.ellipse((45, 150, 58, 163), fill=(30, 30, 30))
                draw.ellipse((130, 150, 143, 163), fill=(30, 30, 30))
                image.save(path, format='PNG')

    api = api_tests.api.create_app(
        embedder_factory=api_tests.FakeEmbedder,
        detector_factory=live_tests.Detector,
        protection_policy=ProtectedImagePolicy([], [], summary={'synthetic_ui_fixture': True}),
        database_path=args.directory / 'gallery.sqlite3',
        live_enabled=True,
        demo_password='synthetic-demo-password-only',
    )
    print('Synthetic UI fixture only: http://127.0.0.1:' + str(args.port), flush=True)
    print('Synthetic PNG directory: ' + str(args.directory), flush=True)
    uvicorn.run(api, host='127.0.0.1', port=args.port, workers=1,
                log_level='warning', access_log=False)


if __name__ == '__main__':
    main()
