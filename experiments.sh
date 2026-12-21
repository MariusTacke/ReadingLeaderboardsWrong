#!/usr/bin/env bash
# All experiments reported in the paper. Requires OPENROUTER_API_KEY and `python scripts/download_data.py`.
set -e
MODELS="openai/gpt-4o-mini openai/gpt-4o openai/gpt-5-mini"

for m in $MODELS; do
  # prompt variants (Fig. 2, 3; Appendix Table 2)
  for b in mmlu scemqa scienceqa; do python scripts/run_mc.py --bench $b --model $m; done
  # modality conditions on the same questions
  python scripts/run_mc.py --bench scienceqa --model $m --variants V0 V2 --modality caption --only-image-items
  python scripts/run_mc.py --bench scienceqa --model $m --variants V0 V2 --modality none --only-image-items
  python scripts/run_mc.py --bench scemqa --model $m --variants V0 V2 --modality none
  # MatSciBench, text-only problems (Fig. 4b)
  python scripts/run_matsci.py --model $m --prompt original
  python scripts/run_matsci.py --model $m --prompt official
  python scripts/run_matsci.py --model $m --prompt official --method tool
done

# MatSciBench: harness check, executor semantics and token budget
python scripts/run_matsci.py --model openai/gpt-4.1 --prompt official
python scripts/run_matsci.py --model openai/gpt-4.1 --prompt official --method tool
python scripts/run_matsci.py --model openai/gpt-4.1 --prompt official --method tool_stdout
python scripts/run_matsci.py --model openai/gpt-5-mini --prompt official --max-tokens 2048

# repeated identical requests
for r in 1 2; do
  python scripts/run_mc.py --bench mmlu --model openai/gpt-4o-mini --variants V1 V2 --repeat $r
  python scripts/run_mc.py --bench scienceqa --model openai/gpt-4o --variants V0 --repeat $r
  python scripts/run_matsci.py --model openai/gpt-4o-mini --prompt official --repeat $r
done
python scripts/run_mc.py --bench scemqa --model openai/gpt-4o --variants V0 V2 --repeat 1
python scripts/run_matsci.py --model openai/gpt-5-mini --prompt official --repeat 1

# scoring
python scripts/judge_matsci.py results/raw/matscibench/*/*_mt*.jsonl --judges official
python scripts/judge_matsci.py results/raw/matscibench/*/base_official_mt8192.jsonl --judges llm alt
