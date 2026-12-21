"""Offline checks for the production-llama router bundle.

Everything here runs without loading a model or contacting a server: config
parsing, launch-command rendering, and the launchd template. Weight paths are
asserted to be absolute, never to exist, so the tests pass on any host.
"""
import configparser
import os
import plistlib
import subprocess
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent / 'production-llama'

QWEN4_ID = '/Users/cmtz/models/qwen4-m4pro/Qwen4-35B-A3B-M4Pro-Q4_0-engram_q5_0.gguf'
GLIMMER_ID = 'glimmer-1.5-30b'


def _load_models_ini():
    # llama.cpp's INI reader accepts top-level keys before any [section]
    # (the "version = 1" preamble); Python's configparser needs a section.
    lines = (BUNDLE / 'router' / 'models.ini').read_text().splitlines()
    first_section = next(i for i, l in enumerate(lines) if l.strip().startswith('['))
    return '[__preamble__]\n' + '\n'.join(lines[first_section:] + lines[:first_section])


def test_models_ini_catalog():
    parser = configparser.RawConfigParser(strict=False)
    parser.optionxform = str  # keys are case-sensitive long option names
    parser.read_string(_load_models_ini())
    assert parser['*']['n-gpu-layers'] == '99'
    assert parser.has_section(QWEN4_ID)
    assert parser.has_section(GLIMMER_ID)
    # every catalog entry pins a model file by absolute path
    for section in (QWEN4_ID, GLIMMER_ID):
        assert parser[section]['model'].startswith('/')
    # prod model stays hot; glimmer stays lazy until requested
    assert parser[QWEN4_ID]['load-on-startup'] == 'true'
    assert 'load-on-startup' not in parser[GLIMMER_ID]
    # speculative arms survive the INI round-trip
    assert parser[QWEN4_ID]['spec-type'] == 'draft-mtp'
    assert parser[GLIMMER_ID]['spec-type'] == 'draft-dflash2'


def test_launch_script_dry_run():
    result = subprocess.run(
        ['bash', str(BUNDLE / 'scripts' / 'launch-llama-router.sh'), '--dry-run'],
        capture_output=True, text=True, check=True)
    cmd = result.stdout.strip()
    assert '--models-preset' in cmd and '--api-key-file' in cmd
    # paths render relative to the bundle, so any checkout is deployable
    assert str(BUNDLE) in cmd
    assert cmd.startswith('/usr/bin/env -i')  # clean environment for children


def test_router_wrapper_syntax_and_env():
    result = subprocess.run(
        ['bash', '-n', str(BUNDLE / 'router' / 'router-server')],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    text = (BUNDLE / 'router' / 'router-server').read_text()
    # the frozen qwen4 profile is exported here, so children inherit it
    for var in ('Q4_TGT_Q', 'Q4_DRAFT_Q', 'Q4_MTP_K', 'Q4_MTP_IDS'):
        assert f'export {var}=' in text
    # the MTP shortlist ships beside the wrapper it points at
    ids_path = BUNDLE / 'router' / 'draft.ids'
    assert os.path.isfile(ids_path) and ids_path.stat().st_size > 100_000


def test_launchd_template_placeholders():
    plist = plistlib.loads((BUNDLE / 'launchd' / 'com.cmtz.llama-router.plist').read_bytes())
    assert plist['Label'] == 'com.cmtz.llama-router'
    args = plist['ProgramArguments']
    assert args[0] == '/bin/bash'
    assert args[1] == '__REPO__/production-llama/scripts/launch-llama-router.sh'
    assert '__HOME__' in plist['StandardErrorPath']
    assert plist['KeepAlive'] and plist['RunAtLoad']


def test_litellm_example_routes_both_models():
    text = (BUNDLE / 'router' / 'litellm.yaml.example').read_text()
    assert QWEN4_ID in text
    assert GLIMMER_ID in text
    # both deployments front the same router port
    assert text.count('http://100.77.249.110:8080/v1') == 2
