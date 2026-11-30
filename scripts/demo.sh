#!/usr/bin/env bash
# 端到端冒烟脚本：对运行中的服务依次演示训练、冻结、查询、训练中冻结/解冻。
# 用法: BASE_URL=http://127.0.0.1:8000 scripts/demo.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
DIM="${FT_INPUT_DIM:-20}"
CAPACITY="${FT_TRAIN_CAPACITY_ROWS:-24}"

json_post() { # $1 path, $2 body
  curl -sS -X POST "${BASE_URL}$1" -H 'Content-Type: application/json' -d "$2"
}

BATCH="$(python3 - "$DIM" <<'PY'
import json, random, sys
dim = int(sys.argv[1]); rng = random.Random(42)
print(json.dumps({
    "features": [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(8)],
    "labels": [rng.randrange(2) for _ in range(8)],
}))
PY
)"

echo "== 1. 当前状态 =="
curl -sS "${BASE_URL}/state" | python3 -m json.tool

echo "== 2. 普通训练一步（特征层+分类层都更新）=="
json_post /train "${BATCH}" | python3 -m json.tool

echo "== 3. 冻结特征层后再训一步（只更新 W2/b2，W1/b1 及其动量不变）=="
json_post /freeze '{"frozen": true}' | python3 -m json.tool
json_post /train "${BATCH}" | python3 -m json.tool

echo "== 4. 计算中先冻结再解冻（compute_delay 模拟慢训练步，冻结立即返回）=="
json_post /freeze '{"frozen": false}' >/dev/null
BODY="$(python3 -c "import json,sys; b=json.loads(sys.argv[1]); b['compute_delay']=0.8; b['wait']=False; print(json.dumps(b))" "${BATCH}")"
JOB_ID="$(json_post /train "${BODY}" | python3 -c "import json,sys;print(json.load(sys.stdin)['job']['job_id'])")"
sleep 0.3
json_post /freeze '{"frozen": true}' | python3 -m json.tool
json_post /freeze '{"frozen": false}' | python3 -m json.tool
echo "等待任务 ${JOB_ID} ..."
sleep 0.8
curl -sS "${BASE_URL}/train/${JOB_ID}" | python3 -m json.tool

echo "== 5. 查看冻结状态 / 权重与动量的形状 =="
curl -sS "${BASE_URL}/freeze" | python3 -m json.tool
curl -sS "${BASE_URL}/weights" | python3 -c "import json,sys; d=json.load(sys.stdin); print({k: (len(v), len(v[0]) if isinstance(v[0], list) else 1) for k,v in d['params'].items()})"
curl -sS "${BASE_URL}/momentum" | python3 -c "import json,sys; d=json.load(sys.stdin); print({k: (len(v), len(v[0]) if isinstance(v[0], list) else 1) for k,v in d['velocities'].items()})"

echo "== 6. 容量上限：等待超时仍占行数，余量不足整批 429，任务结束归还 =="
curl -sS -X POST "${BASE_URL}/reset" >/dev/null
curl -sS "${BASE_URL}/state" | python3 -c "import json,sys; print('容量:', json.load(sys.stdin)['capacity'])"
BIG_BODY="$(python3 - "$DIM" "$CAPACITY" <<'PY'
import json, random, sys
dim, n = int(sys.argv[1]), int(sys.argv[2])
rng = random.Random(7)
print(json.dumps({
    "features": [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(n)],
    "labels": [rng.randrange(2) for _ in range(n)],
    "compute_delay": 1.5, "wait": True, "wait_timeout": 0.1,
}))
PY
)"
echo "-- 提交占满 $CAPACITY 行、只等 0.1s 的请求（返回 running，行数继续占用）"
curl -sS -X POST "${BASE_URL}/train" -H 'Content-Type: application/json' -d "${BIG_BODY}" | python3 -m json.tool
curl -sS "${BASE_URL}/state" | python3 -c "import json,sys; print('占用中:', json.load(sys.stdin)['capacity'])"
echo "-- 余量不足时再提交一整批：HTTP 429 + 剩余行数"
SMALL_BODY="$(python3 -c "import json,sys; b=json.loads(sys.argv[1]); b['features']=b['features'][:1]; b['labels']=b['labels'][:1]; b.pop('wait_timeout'); b.pop('compute_delay'); print(json.dumps(b))" "${BIG_BODY}")"
curl -sS -o /tmp/demo_429.json -w 'HTTP %{http_code}\n' -X POST "${BASE_URL}/train" -H 'Content-Type: application/json' -d "${SMALL_BODY}"
python3 -m json.tool < /tmp/demo_429.json
sleep 1.6
echo "-- 任务结束后行数已归还"
curl -sS "${BASE_URL}/state" | python3 -c "import json,sys; print('归还后:', json.load(sys.stdin)['capacity'])"

echo "== 7. 版本冲突：排队中的旧版批次立即判冲突并归还行数 =="
curl -sS -X POST "${BASE_URL}/reset" >/dev/null
# 每批 6 行：1 个计算中 + 3 个排队 = 24 行，正好占满容量。
QUEUE_BATCH="$(python3 - "$DIM" <<'PY'
import json, random, sys
dim = int(sys.argv[1]); rng = random.Random(7)
print(json.dumps({
    "features": [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(6)],
    "labels": [rng.randrange(2) for _ in range(6)],
}))
PY
)"
FIRST="$(python3 -c "import json,sys; b=json.loads(sys.argv[1]); b.update(compute_delay=1.0, wait=False); print(json.dumps(b))" "${QUEUE_BATCH}")"
FIRST_ID="$(json_post /train "${FIRST}" | python3 -c "import json,sys;print(json.load(sys.stdin)['job']['job_id'])")"
sleep 0.2
QUEUED_IDS=()
for i in 1 2 3; do
  Q_BODY="$(python3 -c "import json,sys; b=json.loads(sys.argv[1]); b.update(compute_delay=0.0, wait=True, wait_timeout=10); print(json.dumps(b))" "${QUEUE_BATCH}")"
  # submit in background so all three queue up behind the first job
  ( curl -sS -o "/tmp/demo_conflict_${i}.json" -w '%{http_code}' -X POST "${BASE_URL}/train" \
      -H 'Content-Type: application/json' -d "${Q_BODY}" > "/tmp/demo_conflict_${i}.status" ) &
  QUEUED_IDS+=($!)
done
sleep 0.4
curl -sS "${BASE_URL}/state" | python3 -c "import json,sys; print('冲突前占用:', json.load(sys.stdin)['capacity'])"
wait "${QUEUED_IDS[@]}"
echo "-- 首个任务提交后，三个排队请求的 HTTP 状态（409 冲突）与行数归还："
for i in 1 2 3; do printf '  请求 %s -> HTTP %s\n' "$i" "$(cat "/tmp/demo_conflict_${i}.status")"; done
python3 - <<'PY'
import json
for i in (1, 2, 3):
    detail = json.load(open(f"/tmp/demo_conflict_{i}.json"))["detail"]
    job = detail["job"]
    print(f"  冲突任务 {job['job_id'][:8]}: status={job['status']} "
          f"conflict_with_version={job['conflict_with_version']} "
          f"features_released={job['features_released']} rows={job['rows']}")
PY
curl -sS "${BASE_URL}/state" | python3 -c "import json,sys; d=json.load(sys.stdin); print('归还后:', d['capacity'], 'version:', d['weights_version'])"
curl -sS "${BASE_URL}/train/${FIRST_ID}" | python3 -c "import json,sys; j=json.load(sys.stdin)['job']; print('首个任务:', j['status'], 'committed_version=', j['committed_version'])"

echo
echo "演示完成。交互式文档: ${BASE_URL}/docs"
