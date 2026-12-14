# Public release status (10 December 2026)

GitHub: https://github.com/Institute-of-One/breast-microcarti-core

Concept DOI (always resolves to the newest version): https://doi.org/10.5281/zenodo.24329145

Issued version DOIs: v0.1.0 https://doi.org/10.5281/zenodo.24329146, v0.2.0 https://doi.org/10.5281/zenodo.25034088.
Zenodo issues a version DOI at the moment it archives a release, so the DOI of the release being prepared cannot be written inside that release. It is recorded in paper/release.json, which is what the manuscript cites.

Public software/results release authorized and completed. The manuscript is prepared for journal submission and has not been accepted. Which journal it is with, and what any of them has decided, is the author's submission history rather than a fact about this software or these results; this file is published, and is also shipped inside the saved-result package that goes to the journal, so it does not carry that history. The following notes include historical pilot stages.

# Ultrasound microcalcification cluster study

Current status 10 December 2026: all 480 phantoms, 3840 images and three AI pathways completed. The manuscript reports detection, geometric classification and particle-localization dissociation, with exploratory saved-result analyses, and now identifies the cause: the shared [-5, 5] preprocessing clip, not the measurement. Peak detection on the unclipped input recovers 239 of 300 particles where the learned map matched none, and retraining once without the clip recovers 191 of 300 (peak_baseline.py, clip_ablation.py, seed_study.py). These are computational results and do not establish clinical replacement of mammography or a physical detectability bound. No additional GPU work is authorized.

Author: Shuji Yamamoto, Institute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan. ORCID 0000-0001-9211-1071. Contact yamamoto@lisit.jp.

Software is MIT licensed. Original documentation, numerical outputs and figures use CC BY 4.0; the adapted public clinical figure has separate original attribution in paper/FIGURE_PROVENANCE.md. Original clinical DICOM files are not redistributed. The repository and the archives are public, and the DOIs listed above are issued.

For saved-result reproducibility use paper/Online_Resource_2.zip and its REPRODUCING.txt. Scientific results remain unchanged. Experimental accounting for the original study is approximately 17.18 + U device-hours, where the interrupted duration U is unknown; exact 24-device-hour compliance is not asserted. The analyses added after review are ledgered separately: 0.33 device-hours for the six-seed study plus one additional training run for the clip ablation. The research candidate remains unnumbered.

## Historical pilot progress

The following entries describe earlier stages and do not supersede the current status above.

# Breast microcalcification USCT feasibility pilot

新規IoO研究候補、番号未割当。臨床代替性を検証する研究ではありません。

- [成立性計画](docs/FEASIBILITY.md)
- [実行前の固定仕様・物性・ライセンス・出典](docs/SPECIFICATION.md)
- [成立性判定：縮小・再設計](docs/FEASIBILITY_RESULT.md)
- [クラスター分布とROIを中心とする研究設計](docs/RESEARCH_DESIGN.md)
- [US単独入力＋X-ray風超解像・強調：次の最小実験v2](docs/NEXT_MINIMUM_EXPERIMENT.md)
- [対応付き公開データ確認：BCMID／KAU-BCMD](docs/PAIRED_DATA_AUDIT.md)
- [v2実行後の成立性判定：AI比較前で技術保留](docs/V2_FEASIBILITY_RESULT.md)
- [RTX3080 GPU benchmark：1枚の精度・速度は通過](docs/GPU_BENCHMARK_RESULT.md)
- [JSRT指定サイト・miniJSRT超解像データ調査](docs/JSRT_DATA_AUDIT.md)

pilot-v1は主96条件・感度128条件・収束24確認を完了。既知背景の2D円柱モデルに条件付けた結果であり、臨床的検出限界ではありません。v2は超音波単独の検出・配置分類、MGは学習・検証参照、X-ray風SR mapを強調表示とAI解析の比較経路とする方向です。

v2実行ではBCMIDのCC BY 4.0・公開表・ZIP目録を確認し、対応付き微小石灰化真値はゲート未達。合成クラスター8条件の相互散乱と代表4条件の収束を検査しました。正確な画像生成の現CPU実装は内枠超過の見積りとなり、US直接／通常強調／X-ray風SRの3経路学習・評価は未実施です。技術保留をUS／AIの無効と解釈しません。独立AIレビュー・独立物理検証は未実施。外部AI送信・公開は未承認です。

v2の実行証拠はresults/pilot-v2/summary.json、検査は`python verify_v2.py`。`audit_bcmid.py`は公開metadataのみを取得します。現在の資源ゲート判断を確認せず、全例生成や計測benchmarkを反復しないでください。

その後のGPU再試行では、RTX3080で128×128の1枚を54.57秒で再構成し、CPU参照16点との誤差は5%以内、VRAM予約最大3.26 GiBでした。全例を約14.55 GPU時間と見積もるため、残余内枠約2時間での3経路AI比較は未実施です。証拠はresults/gpu-benchmark/summary.json、検査は`python verify_gpu.py`（CUDA必須、21件成功）。GPU benchmark画像はmatched-filter scoreでありAI／超解像出力ではありません。JSRT案内先のMGデータと胸部X線SR教材を確認しましたが、今回のpaired US参照は追加できていません。

再現（インストール済み依存が必要）：`python verify.py`、`python pilot.py --output results/new-run`、`python plot_results.py`。pilotは仕様hashと期限を検査し、既存結果の上書きを拒否します。plot_results.pyは正本results/pilot-v1を描画します。
