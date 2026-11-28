#!/usr/bin/env bash
# Poda com reabilitação no RunPod (Qwen3.6-35B-A3B podado para matemática, reabilitado pelo Qwen3.8-27B).
#   cd /workspace && (git -C costureiro pull || git clone https://github.com/thiagobueno5569/costureiro) && bash costureiro/poda.sh
# Pod: 1 placa de 80-96 GB (RTX PRO 6000, H100, A100 80 GB) e 300 GB de disco. Argumentos extras vão para o poda_plastica.py.
cd "$(cd "$(dirname "$0")" && pwd)"
mkdir -p resultados/poda
[ -d /workspace ] && export HF_HOME=/workspace/hf
setsid nohup bash -c '
python -m pip install -q -r requirements.txt
python -m pip install -q vllm math-verify datasets "peft>=0.17" sympy cmake
bash garantir_torch.sh
python -c "import vllm, transformers, peft; from transformers import Qwen3_5MoeForCausalLM; print(\"vllm\", vllm.__version__, \"transformers\", transformers.__version__, \"peft\", peft.__version__)"
python -c "import exportar; exportar.obter_conversor(); exportar.obter_quantizador()"
python poda_plastica.py --fp8-professor "$@"
' _ "$@" > resultados/poda/saida.txt 2>&1 < /dev/null &
echo "Rodando. Acompanhe com:  watch -n 20 bash /workspace/costureiro/painel_poda.sh"
