#!/usr/bin/env bash
# Painel da poda com reabilitação (só ASCII, para o terminal web do RunPod)
cd "$(cd "$(dirname "$0")" && pwd)"
a() { iconv -f utf-8 -t ascii//TRANSLIT 2>/dev/null || cat; }
echo "=== GERENTE ==="; tail -n 12 resultados/poda/gerente.log 2>/dev/null | a
echo "=== PASSO ATUAL ==="; f=$(ls -t resultados/poda/*.log 2>/dev/null | grep -v gerente | head -1)
[ -n "$f" ] && { echo "$(basename $f)"; tr '\r' '\n' < "$f" | grep -v '^\s*$' | tail -n 4 | cut -c1-150 | a; }
echo "=== INSTALACAO ==="; tail -n 2 resultados/poda/saida.txt 2>/dev/null | cut -c1-150 | a
echo "=== PLACA E DISCO ==="; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null
df -h /workspace 2>/dev/null | tail -1
