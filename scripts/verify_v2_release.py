"""Automated end-to-end verification gate for the V2 report, codebase, and submission package."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
import pandas as pd


def check_report_numbers(root: Path, tex_text: str):
    v2 = root / 'analysis/v2'
    df = pd.read_csv(v2 / 'summary_metrics.csv')
    grp = pd.read_csv(v2 / 'group_summary.csv')
    dedup = pd.read_csv(v2 / 'grocery_dedup_sensitivity.csv').set_index('model')
    mech = json.loads((v2 / 'mechanism_diagnostics.json').read_text(encoding='utf-8'))

    checked = 0
    # Check all 6 main models x 2 datasets x (HR@5, NDCG@5, HR@20, NDCG@20, CC@20, ILD@20, F1@20)
    main_models = ['caser', 'gru4rec', 'sasrec', 'patt2', 'lcpatt2', 'cmrpatt']
    for ds in ['grocery', 'ml1m']:
        for m in main_models:
            for met in ['HR@5', 'NDCG@5', 'HR@20', 'NDCG@20', 'CC_unique@20', 'ILD_Jaccard_unique@20', 'F1@20']:
                row = df[(df.dataset == ds) & (df.model == m) & (df.metric == met)].iloc[0]
                token = f"{row['mean']:.4f}\\pm{row['sample_std']:.4f}"
                assert token in tex_text, f"Missing exact table entry {ds}/{m}/{met}: {token}"
                checked += 1

    # Check all ablation rows (both global metrics and 21-30 long-sequence column)
    abl_models = ['cmrpatt', 'cmrpatt_no3dpp', 'cmrpatt_norelpool', 'cmrpatt_novarrec', 'cmrpatt_bpronly', 'patt2']
    for ds in ['grocery', 'ml1m']:
        for m in abl_models:
            for met in ['HR@5', 'NDCG@5', 'HR@20', 'NDCG@20']:
                row = df[(df.dataset == ds) & (df.model == m) & (df.metric == met)].iloc[0]
                token = f"{row['mean']:.4f}\\pm{row['sample_std']:.4f}"
                assert token in tex_text, f"Missing ablation entry {ds}/{m}/{met}: {token}"
                checked += 1
            grow = grp[(grp.dataset == ds) & (grp.model == m) & (grp.group == '21-30')].iloc[0]
            gtoken = f"{grow['mean']:.4f}\\pm{grow['sample_std']:.4f}"
            assert gtoken in tex_text, f"Missing 21-30 ablation entry {ds}/{m}: {gtoken}"
            checked += 1

    # Check key stratified & diagnostic numbers mentioned in prose
    gro_21_30 = grp[(grp.dataset == 'grocery') & (grp.model == 'cmrpatt') & (grp.group == '21-30')].iloc[0]
    assert f"{gro_21_30['mean']:.4f}" in tex_text
    ml_macro = grp[(grp.dataset == 'ml1m') & (grp.model == 'cmrpatt') & (grp.group == 'user-macro')].iloc[0]
    assert f"{ml_macro['mean']:.4f}\\pm{ml_macro['sample_std']:.4f}" in tex_text
    assert f"{dedup.loc['cmrpatt', 'dedup_mean']:.4f}" in tex_text

    lp_g = mech['learned_params']['grocery']
    lp_m = mech['learned_params']['ml1m']
    assert f"{lp_g['pool_gate_mean']:.4f}\\pm{lp_g['pool_gate_std']:.4f}" in tex_text
    assert f"{lp_m['pool_gate_mean']:.4f}\\pm{lp_m['pool_gate_std']:.4f}" in tex_text
    checked += 5
    return checked


def verify_zip(zip_path: Path, xelatex_bin: str):
    assert zip_path.exists(), f"Missing submission ZIP: {zip_path}"
    bad_exts = {'.pt', '.npz', '.pyc', '.aux', '.log', '.out', '.toc', '.synctex'}
    with zipfile.ZipFile(zip_path, 'r') as zf:
        corrupt = zf.testzip()
        assert corrupt is None, f"Corrupt member in ZIP: {corrupt}"
        names = zf.namelist()
        for n in names:
            ext = Path(n).suffix.lower()
            assert ext not in bad_exts, f"Unwanted artifact {n} inside ZIP"
            assert '__pycache__' not in n and '.git/' not in n, f"Unwanted dir in ZIP: {n}"
        required = [
            '机器学习期末作业报告.pdf',
            'report/机器学习期末作业报告.tex',
            'report/figures/fig1_architecture.pdf',
            'report/figures/fig2_mechanism_diagnostics.pdf',
            'report/figures/fig3_convergence_and_ablation.pdf',
            'report/figures/fig4_stratified_analysis.pdf',
            'report/figures/fig5_accuracy_diversity.pdf',
            'code/README.md',
            'code/requirements.txt',
            'code/implementation/PAtt2.py',
            'code/implementation/CMRPAtt.py',
            'code/scripts/test_patt.py',
            'code/scripts/test_cmrpatt.py',
            'code/scripts/run_v2_entry.py',
            'code/scripts/analyze_v2_complete.py',
            'code/analysis/v2/summary_metrics.csv',
            'code/analysis/v2/audit_summary.json',
        ]
        for req in required:
            assert req in names, f"Missing required file in ZIP: {req}"

        with tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp)
            rep_dir = Path(tmp) / 'report'
            for _ in range(2):
                r = subprocess.run(
                    [xelatex_bin, '-interaction=nonstopmode', '-halt-on-error', '机器学习期末作业报告.tex'],
                    cwd=str(rep_dir), capture_output=True, text=True, encoding='utf-8', errors='replace',
                )
                assert r.returncode == 0, f"Standalone XeLaTeX compile failed in ZIP:\n{r.stdout[-1500:]}"
            assert (rep_dir / '机器学习期末作业报告.pdf').exists()
    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    return {'zip_entries': len(names), 'zip_bytes': zip_path.stat().st_size, 'zip_sha256': sha256}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--python-bin', type=str, required=True)
    parser.add_argument('--xelatex-bin', type=str, required=True)
    parser.add_argument('--zip-path', type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()

    # 1. Run unit tests
    for script in ['scripts/test_patt.py', 'scripts/test_cmrpatt.py']:
        res = subprocess.run([args.python_bin, str(root / script), '--root', str(root)], capture_output=True, text=True)
        assert res.returncode == 0, f"Unit test failed ({script}): {res.stderr}\n{res.stdout}"
    res_div = subprocess.run([args.python_bin, str(root / 'scripts/diversity_metrics.py')], capture_output=True, text=True)
    assert res_div.returncode == 0, f"Diversity unit test failed: {res_div.stderr}"

    # 2. Check report source, CJK counts, figures, numbers, and compilation log
    tex_path = root / 'report/v2/机器学习期末作业报告.tex'
    pdf_path = root / 'report/v2/机器学习期末作业报告.pdf'
    log_path = root / 'report/v2/机器学习期末作业报告.log'
    assert tex_path.exists() and pdf_path.exists() and log_path.exists()

    tex_src = tex_path.read_text(encoding='utf-8')
    no_comments = re.sub(r'(?<!\\)%.*', '', tex_src)
    doc_body = no_comments.split(r'\begin{document}', 1)[1].split(r'\end{document}', 1)[0]
    total_cjk = len(re.findall(r'[\u4e00-\u9fff]', doc_body))

    prose = doc_body.split(r'\begin{thebibliography}', 1)[0]
    prose = re.sub(r'\\begin\{table\}.*?\\end\{table\}', '', prose, flags=re.S)
    prose = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', '', prose, flags=re.S)
    body_cjk = len(re.findall(r'[\u4e00-\u9fff]', prose))

    assert 3000 <= body_cjk <= 5000, f"Body CJK {body_cjk} out of [3000, 5000]"
    assert 3000 <= total_cjk <= 5000, f"Total CJK {total_cjk} out of [3000, 5000]"

    figs = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', no_comments)
    assert 1 <= len(figs) <= 10, f"Figure count {len(figs)} exceeds 10"
    for f in figs:
        assert (root / 'report/v2/figures' / f).exists(), f"Missing figure {f}"

    log_txt = log_path.read_text(encoding='utf-8', errors='ignore')
    assert 'LaTeX Warning: Reference' not in log_txt, "Undefined references in log"
    assert 'LaTeX Warning: Citation' not in log_txt, "Undefined citations in log"
    overfull = [ln for ln in log_txt.splitlines() if 'Overfull \\hbox' in ln]
    assert len(overfull) == 0, f"Overfull hbox found: {overfull}"

    checked_nums = check_report_numbers(root, tex_src)

    report = {
        'status': 'V2_RELEASE_VERIFICATION_PASS',
        'body_cjk_chars': body_cjk,
        'total_cjk_chars': total_cjk,
        'figure_count': len(figs),
        'verified_table_and_prose_numbers': checked_nums,
        'overfull_boxes': len(overfull),
        'pdf_bytes': pdf_path.stat().st_size,
        'pdf_sha256': hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
    }

    if args.zip_path is not None:
        report.update(verify_zip(args.zip_path.resolve(), args.xelatex_bin))

    out_path = root / 'analysis/v2/release_verification.json'
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
