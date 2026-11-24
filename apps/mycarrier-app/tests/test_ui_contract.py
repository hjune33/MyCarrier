"""Frontend contract tests without a model, protected photos, or a browser."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

PAGE = Path(__file__).resolve().parents[1] / "index.html"


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids = {}
        self.labels = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids[attrs["id"]] = (tag, attrs)
        if tag == "label" and "for" in attrs:
            self.labels.append(attrs["for"])


def run_js(assertions):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for behavioral frontend contract checks")
    program = r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[1],'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const context={module:{exports:{}}};
vm.runInNewContext(script,context,{filename:'index.html inline script'});
const ui=context.module.exports;
""" + assertions
    subprocess.run([node, "-e", program, str(PAGE)], check=True, capture_output=True, text=True)


def test_labeled_two_photo_registration_and_no_video_upload():
    html = PAGE.read_text()
    page = Page(html)
    assert set(page.labels) <= set(page.ids)
    for identifier in ("reg_front", "reg_side", "search_file"):
        tag, attrs = page.ids[identifier]
        assert tag == "input" and attrs["type"] == "file"
        assert "video" not in attrs["accept"] and "multiple" not in attrs
    assert page.ids["reg_angles"][1]["type"] == "checkbox"
    assert "disabled" in page.ids["reg_btn"][1]
    assert "required" not in page.ids["reg_flight"][1]
    assert "/register_video" not in html
    assert "innerHTML" not in html and "insertAdjacentHTML" not in html
    assert "textContent" in html


def test_registration_requires_exactly_two_and_explicit_angle_confirmation():
    run_js(r"""
const photo={name:'front.jpg',type:'image/jpeg',size:1024};
const side={name:'side.png',type:'image/png',size:2048};
assert.equal(ui.validateRegistration([photo,side],true),'');
for(const pair of [[],[photo],[photo,side,photo],[photo,undefined]])assert.notEqual(ui.validateRegistration(pair,true),'');
for(const confirmed of [false,undefined,'true',1])assert.notEqual(ui.validateRegistration([photo,side],confirmed),'');
// Metadata equality does not prove byte equality: server hashes remain authoritative.
assert.equal(ui.validateRegistration([photo,{...photo}],true),'');
""")


def test_unsupported_video_gif_empty_and_extension_fallback():
    run_js(r"""
for(const file of [null,{name:'x.jpg',type:'image/jpeg',size:0},{name:'x.mp4',type:'video/mp4',size:8},{name:'x.gif',type:'image/gif',size:8}])assert.notEqual(ui.validateImage(file),'');
assert.equal(ui.validateImage({name:'PHONE.HEIC',type:'',size:8}),'');
assert.equal(ui.validateImage({name:'x.avif',type:'image/avif',size:8}),'');
assert.notEqual(ui.validateImage({name:'not-an-image.exe',type:'',size:8}),'');
""")


def test_notification_requires_accepted_matching_explicit_target_and_server_decision():
    run_js(r"""
const d={top1_id:3,similarity:.85,accepted:true,notification_recommended:true,push_sent:false};
assert.equal(ui.searchPresentation(d,'3').notification,true);
assert.equal(ui.searchPresentation(d,'').notification,false);
assert.equal(ui.searchPresentation(d,'4').notification,false);
assert.equal(ui.searchPresentation({...d,notification_recommended:false},'3').notification,false);
assert.equal(ui.searchPresentation({...d,accepted:false},'3').notification,false);
assert.equal(ui.searchPresentation({...d,accepted:false},'3').tone,'bad');
assert.equal(ui.searchPresentation(d,'4').tone,'neutral');
""")


def test_empty_gallery_and_malformed_response_do_not_show_a_match():
    run_js(r"""
assert.equal(ui.searchPresentation({top1_id:null,similarity:null,accepted:false},'').empty,true);
for(const data of [null,{}, {top1_id:null,similarity:null,accepted:true},
  {top1_id:3,similarity:'0.9',accepted:true},{top1_id:3,similarity:NaN,accepted:true},
  {top1_id:3,similarity:1.2,accepted:true},{top1_id:0,similarity:.8,accepted:true},
  {top1_id:3,similarity:.8,accepted:true,push_sent:true}])assert.throws(()=>ui.searchPresentation(data,''));
""")


def test_stale_search_and_list_responses_are_invalidated():
    run_js(r"""
const gate=ui.createLatestRequestGate(),first=gate.next(),second=gate.next();
assert.equal(gate.current(first),false);assert.equal(gate.current(second),true);
gate.invalidate();assert.equal(gate.current(second),false);
assert.equal(gate.current(gate.next()),true);
""")


def test_validation_errors_are_readable_data_not_html():
    run_js(r"""
assert.equal(ui.errorMessage({detail:[{msg:'사진은 2장이어야 합니다'},{msg:'각도를 확인해주세요'}]}),'사진은 2장이어야 합니다 / 각도를 확인해주세요');
const markup='<img src=x onerror=alert(1)>';
assert.equal(ui.errorMessage({message:markup}),markup);
assert.ok(ui.errorMessage({detail:{message:'지원하지 않는 이미지입니다'}}).includes('이미지'));
assert.ok(ui.errorMessage(null).length>0);
assert.equal(ui.errorMessage({message:'x'.repeat(1000)}).length,500);
""")


def test_similarity_is_decimal_and_never_probability_or_sent_push():
    html = PAGE.read_text()
    assert "data.similarity.toFixed(4)" in html
    assert "유사도는 정답 확률이 아니에요" in html
    assert "실제 푸시를 전송하지 않아요" in html
    assert "서로 다른 각도" in html
    assert "data.similarity * 100" not in html
    assert "data.similarity*100" not in html
    assert re.search(r"body\.append\('different_angles_confirmed','true'\)", html)


def test_ui_contract_retains_flight_details_delete_and_version_metadata():
    html = PAGE.read_text()
    for endpoint in ("'/register'", "'/search'", "'/carriers'", "'/carriers/'", "'/flight?flight_no='"):
        assert endpoint in html
    assert "method:'DELETE'" in html
    for key in ("model_version", "gallery_version", "compatible_model", "target_carrier_id"):
        assert key in html
    for identifier in ("reg_result", "search_result", "ca_result", "fl_result"):
        assert Page(html).ids[identifier][1]["aria-live"] == "polite"
