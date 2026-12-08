# The single-turn grading room: the envs' packages, their pinned data and room_grader.py; no network at grading.
#
#   ctx/  envs.json        {"<env>": "<module>:<Class>"}, the packages' replay entrypoints
#         reqs.txt         their pinned dependencies (no VCS lines: build those as wheels)
#         *.whl            the env packages (and any dependency built from git)
#         fetch.py         optional: downloads pinned data into HF_HOME at build time
#         provenance.json  where each env package was built from: {"<env>": {"repo", "commit", "subdirectory",
#                          "wheel_sha256"}}; `room_grader.py manifest` reports it, and a registry version's
#                          qualification checks it against the version's pinned source
#   docker build -f images/single-turn-grader/Dockerfile --build-context src=src/reliquary_sandbox_service/single_turn ctx/
#
# Then push it and pin it by digest (GraderRooms refuses a tag).
FROM docker.io/library/python@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
ENV HF_HOME=/opt/hf PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /opt/grader
COPY reqs.txt *.whl ./
RUN python -m pip install -q --no-cache-dir --no-deps -r reqs.txt ./*.whl && rm -f ./*.whl
COPY envs.json provenance.json fetch.py* ./
RUN if [ -f fetch.py ]; then python fetch.py; fi
ENV HF_HUB_OFFLINE=1
# The official image ships no stdlib bytecode, and a code env's test processes cannot write any (RLIMIT_FSIZE 0):
# without it every test case recompiles what it imports (measured 4-5x slower per answer).
RUN python -m compileall -q -j 0 /usr/local/lib/python3.12 > /dev/null
COPY --from=src room_grader.py ./
RUN python -c "import json, importlib; [importlib.import_module(e.split(':')[0]) for e in json.load(open('envs.json')).values()]"
