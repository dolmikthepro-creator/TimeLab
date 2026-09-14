"""Finalize evidence and source manifests after completed MTF research checks."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_reversal_study as first,mtf_pullback_study as second


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    root=Path(__file__).resolve().parents[1]
    assert read(first.OUT/'protocol.json')==json.loads(json.dumps(first.protocol()))
    assert read(second.OUT/'protocol.json')==json.loads(json.dumps(second.protocol()))
    first_check=read(first.OUT/'checks.json');second_check=read(second.OUT/'checks.json')
    extra=second.OUT/'additional_2026-07-13_to_08-21';extra_check=read(extra/'checks.json')
    assert first_check['all_checks']==second_check['status']==extra_check['status']=='PASS'
    assert read(extra/'data_audit.json')['status']=='PASS'
    assert not any(x['tick_audit'] for x in (first_check,second_check,extra_check))
    program=read(first.OUT/'program_check.json')
    for name,expected in program['shipped_hashes'].items():
        assert sha(Path('bridge')/name)==expected
        shipped=next(p for p in Path('x64/Release').rglob(name) if 'data' not in p.parts)
        assert sha(shipped)==expected
    reports=[]
    for study in ('mtf_reversal','mtf_pullback'):
        day='2026-09-08' if study.endswith('reversal') else '2026-09-09'
        run=subprocess.run(['node','tests/verify_'+study+'_report.cjs',f'reports/{study}_{day}.html'],capture_output=True,text=True,check=True)
        reports.append(json.loads(run.stdout))
    subprocess.run(['git','diff','--check'],check=True)
    snapshot=second.OUT/'final_source_snapshot';snapshot.mkdir(exist_ok=True)
    sources=[*Path('research').glob('mtf_*.py'),Path('bridge/mtf_reversal_patterns.py'),
             Path('src/main.cpp'),Path('TimePatern.vcxproj'),Path('README.md'),
             *Path('tests').glob('*mtf*.py'),*Path('tests').glob('*mtf*.cjs')]
    manifest={}
    for path in sources:
        destination=snapshot/path;destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists() and sha(destination)!=sha(path):raise RuntimeError('Final snapshot changed: '+str(path))
        if not destination.exists():shutil.copy2(path,destination)
        manifest[str(path)]=sha(path)
    assets=[*Path('reports').glob('mtf_*.md'),*Path('reports').glob('mtf_*.html'),
            *Path('reports/mtf_reversal_2026-09-08').glob('*'),*Path('reports/mtf_pullback_2026-09-09').glob('*')]
    result={'status':'PASS','finished_utc':datetime.now(timezone.utc).isoformat(),
        'unit_tests':{'passed':278,'command':"py -X utf8 -m unittest discover -s tests -p 'test_*.py'",'evidence':'Completed run in task output: Ran 278 tests in 2.361s, OK; not rerun by this manifest script.'},
        'build':{'configuration':'Release x64','status':'PASS','exe_sha256':sha('x64/Release/TimePatern.exe')},
        'frozen_protocols_match':True,'program_rows':program['visible_rows'],'shipped_hashes_match':True,
        'cash_cases':sum(x['cash_cases'] for x in (first_check,second_check,extra_check)),
        'tick_paths_including_delay_repeats':sum(x['tick_paths'] for x in (first_check,second_check,extra_check)),
        'report_filters':reports,'static_figures_visually_inspected':5,'native_window_visually_inspected':False,
        'strategy_confirmed':False,'goal_2000usd_reached':False,'live_orders_sent':False,
        'sources':manifest,'artifacts':{str(p):sha(p) for p in assets},
        'protocol_files':{str(p):sha(p) for p in (first.OUT/'protocol.json',second.OUT/'protocol.json',extra/'protocol.json')},
        'results':{'prior_chosen_year_usd':1085.7604810168727,'prior_chosen_year_stress_usd':1003.1327501685322,
                   'descriptive_best_year_usd':1136.579786685112,'additional_39_days_separate_account_usd':993.8413960000001},
        'data_note':'All periods previously explored somewhere in project; no independent confirmation. Full original cache preserved.'}
    first.write_json(second.OUT/'final_checks.json',result)
    print(json.dumps({k:result[k] for k in ('status','cash_cases','tick_paths_including_delay_repeats','program_rows','frozen_protocols_match')},ensure_ascii=False))


if __name__=='__main__':main()
