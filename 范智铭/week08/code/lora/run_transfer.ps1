# -*- coding: utf-8 -*-
<#
 第 5 步：通用 → 金融 域迁移（S1 / S2 / S3）

 三段式设计（每段独立出分，adapter 逐段继承）：
   S1  通用微调   train=lcqmc 30k            val=lcqmc validation
   S2  金融增训   train=bq_corpus 10k        val=bq validation   ← 在 S1 的 adapter 上继续
   S3  混合对照   train=lcqmc+bq 混合         val=bq validation

 为什么 val 这样选（很关键，别改）：
   - S1 在通用域上选优，避免它提前「看到」金融验证集；
   - S2/S3 用 bq_corpus/validation 选优，最终在 **afqmc/validation（跨域）** 和
     **bq_corpus/test（同域 held-out）** 上报，val 与最终评测集不重叠。

 用法（在 week08 目录下）：
   powershell -ExecutionPolicy Bypass -File code\lora\run_transfer.ps1
#>

$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

$C = $PSScriptRoot                      # code\lora
$ROOT = Split-Path $C -Parent           # code
$WS = Split-Path $ROOT -Parent          # week08
$CKPT = Join-Path $ROOT 'outputs\checkpoints'
$LOG = Join-Path $ROOT 'outputs\logs'
New-Item -ItemType Directory -Force $LOG | Out-Null

$trainScript = Join-Path $ROOT 'biencoder\train_qwen3.py'
$logFile = Join-Path $LOG 'transfer_all.log'

function Log($msg) {
    $line = "[$(Get-Date -Format 'HH:mm:ss')] $msg"
    Write-Host $line
    $line | Out-File -FilePath $logFile -Append -Encoding UTF8
}

function Run($name, $argv) {
    Log "开始 $name"
    & python $trainScript @argv *>&1 | Out-File -FilePath $logFile -Append -Encoding UTF8
    $code = $LASTEXITCODE
    if ($code -ne 0) { Log "$name 失败 exit=$code"; throw "$name failed" }
    Log "$name 完成"
}

"" | Out-File -FilePath $logFile -Encoding UTF8
Log "===== 域迁移开始 ====="

# ── S1：通用域（LCQMC）────────────────────────────────────────────────────
Run 'S1_lcqmc' @(
    '--loss', 'triplet',
    '--train_file', 'lcqmc/train_sample_30k.jsonl',
    '--val_file',   'lcqmc/validation.jsonl',
    '--epochs', '3', '--tag', 's1_lcqmc'
)

# ── S2：金融域增训（BQ），从 S1 adapter 继续 ─────────────────────────────
$s1 = Join-Path $CKPT 'biencoder_triplet_qwen3_s1_lcqmc_lora'
if (-not (Test-Path $s1)) { throw "找不到 S1 adapter: $s1" }
Log "S2 从 S1 adapter 继续：$s1"
Run 'S2_bq_from_s1' @(
    '--loss', 'triplet',
    '--train_file', 'bq_corpus/train_sample_10k.jsonl',
    '--val_file',   'bq_corpus/validation.jsonl',
    '--init_adapter', $s1,
    '--epochs', '3', '--tag', 's2_bq'
)

# ── S3：混合对照（LCQMC + BQ），从基座重训 ───────────────────────────────
$mixOut = Join-Path $ROOT 'data\mix\lcqmc_bq_mix.jsonl'
Log "生成混合训练集 → $mixOut"
& python (Join-Path $ROOT 'tools\mix_data.py') `
    --inputs (Join-Path $ROOT 'data\lcqmc\train_sample_30k.jsonl') `
             (Join-Path $ROOT 'data\bq_corpus\train_sample_10k.jsonl') `
    --out $mixOut 2>&1 | Out-File -FilePath $logFile -Append -Encoding UTF8

Run 'S3_mix' @(
    '--loss', 'triplet',
    '--train_file', 'mix/lcqmc_bq_mix.jsonl',
    '--val_file',   'bq_corpus/validation.jsonl',
    '--epochs', '3', '--tag', 's3_mix'
)

Log "===== 域迁移全部完成 ====="
