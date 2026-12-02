# -*- coding: utf-8 -*-
<#
 训练完成后的评测流水线（E5 / E6 / E7 + 跨域）

 前置：E2b(infonce) / E3(triplet) / E4(crossencoder) 三个训练已跑完。
 注意：**必须串行**。8 GB 卡上并发两个进程会互相拖慢且不报错（见项目文档 §7.3）。

 用法（在 week08 目录下）：
   powershell -ExecutionPolicy Bypass -File code\run_evals.ps1
#>

# 注意：不能用 'Stop'。python 启动时 torch 会往 stderr 打一行
# "Redirects are currently not supported in Windows" 的 NOTE，
# 在 Stop 模式下它会被当成 NativeCommandError 直接掐断整条流水线。
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

$ROOT = $PSScriptRoot
$CKPT = Join-Path $ROOT 'outputs\checkpoints'
$LOG = Join-Path $ROOT 'outputs\logs\evals_all.log'
New-Item -ItemType Directory -Force (Split-Path $LOG -Parent) | Out-Null
"" | Out-File -FilePath $LOG -Encoding UTF8

$bi_inf = Join-Path $CKPT 'biencoder_infonce_qwen3_lora'
$bi_tri = Join-Path $CKPT 'biencoder_triplet_qwen3_lora'
$bi_cos = Join-Path $CKPT 'biencoder_cosine_qwen3_lora'
$ce     = Join-Path $CKPT 'crossencoder_qwen3_lora'

function Run($name, $argv) {
    $l = "[$(Get-Date -Format 'HH:mm:ss')] >>> $name"
    Write-Host $l; $l | Out-File -FilePath $LOG -Append -Encoding UTF8
    & python @argv *>&1 | Out-File -FilePath $LOG -Append -Encoding UTF8
    $code = $LASTEXITCODE
    $l = "[$(Get-Date -Format 'HH:mm:ss')] <<< $name exit=$code"
    Write-Host $l; $l | Out-File -FilePath $LOG -Append -Encoding UTF8
}

# ── E5：双塔向量直接判定（成对，各方案重标阈值）────────────────────────
Run 'E5_infonce_afqmc' @(
    (Join-Path $ROOT 'eval\eval_qwen3.py'),
    '--mode', 'biencoder', '--adapter', $bi_inf,
    '--data_file', 'afqmc/validation.jsonl', '--tag', 'e5_infonce')

Run 'E5_triplet_afqmc' @(
    (Join-Path $ROOT 'eval\eval_qwen3.py'),
    '--mode', 'biencoder', '--adapter', $bi_tri,
    '--data_file', 'afqmc/validation.jsonl', '--tag', 'e5_triplet')

Run 'E5_cosine_afqmc' @(
    (Join-Path $ROOT 'eval\eval_qwen3.py'),
    '--mode', 'biencoder', '--adapter', $bi_cos,
    '--data_file', 'afqmc/validation.jsonl', '--tag', 'e5_cosine')

# ── E4 复评（成对）────────────────────────────────────────────────────
Run 'E4_cross_afqmc' @(
    (Join-Path $ROOT 'eval\eval_qwen3.py'),
    '--mode', 'crossencoder', '--adapter', $ce,
    '--data_file', 'afqmc/validation.jsonl', '--tag', 'e4_afqmc')

# ── 跨域：BQ（金融 FAQ 域）held-out test ──────────────────────────────
Run 'E5_infonce_on_bqtest' @(
    (Join-Path $ROOT 'eval\eval_qwen3.py'),
    '--mode', 'biencoder', '--adapter', $bi_inf,
    '--data_file', 'bq_corpus/test.jsonl', '--tag', 'e5_infonce_bq')

Run 'E4_cross_on_bqtest' @(
    (Join-Path $ROOT 'eval\eval_qwen3.py'),
    '--mode', 'crossencoder', '--adapter', $ce,
    '--data_file', 'bq_corpus/test.jsonl', '--tag', 'e4_cross_bq')

# ── E6：两阶段级联（K 扫描）──────────────────────────────────────────
Run 'E6_cascade_afqmc' @(
    (Join-Path $ROOT 'eval\eval_cascade.py'),
    '--data_file', 'afqmc/validation.jsonl', '--ks', '10', '20', '50')

# ── E7：FAQ 两库 × 四方案 ────────────────────────────────────────────
foreach ($domain in 'general', 'finance') {
    foreach ($m in 'bi_infonce', 'bi_triplet', 'bi_cosine', 'bi_cross') {
        Run "E7_faq_${domain}_$m" @(
            (Join-Path $ROOT 'faq\eval_faq.py'),
            '--domain', $domain, '--method', $m, '--topk', '10')
    }
}

# ── 汇总 ─────────────────────────────────────────────────────────────
Run 'summarize' @((Join-Path $ROOT 'eval\summarize_results.py'))

$l = "[$(Get-Date -Format 'HH:mm:ss')] ==== 评测流水线完成 ===="
Write-Host $l; $l | Out-File -FilePath $LOG -Append -Encoding UTF8
