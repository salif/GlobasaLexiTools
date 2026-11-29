# Globasa print-script pipeline. From the repo root:
#     make -C print_script                    run what changed, render, save the run (out/review.html)
#     NOTE="wider vowel box" make -C print_script    the same, with a note shown on the review page
#     make -C print_script free               the older search with free (minor-gated) reductions
#     make -C print_script test               Rust vs Python search tests
#     make -C print_script rust               rebuild the Rust search (cargo, or the shared toolchain)
# Each stage reruns only when its inputs are newer (code, settings in the scripts, data).
PY      := ../venv/bin/python
ROOT    := ..
STATS   := out/block_stats.json
POOL    := cache/pool.json
ASSIGN  := out/assignment.json
SAMPLE  := out/sample.png
STAMP   := out/.snapshot

.PHONY: all free test rust clean-cache
all: $(STAMP)

$(STATS): block_stats.py blockgram.py $(ROOT)/word-list.csv $(ROOT)/Doxo_passages.tmx
	$(PY) block_stats.py

# glyph_pool.py exits early when its cache key (PARAMS + code) is unchanged; touch keeps make in step
$(POOL): glyph_pool.py topo.py ../shorthand_geometry.py
	$(PY) glyph_pool.py
	touch $(POOL)

$(ASSIGN): assign_rules.py problem.py search.py topo.py $(STATS) $(POOL)
	$(PY) assign_rules.py

$(SAMPLE): render_sample.py $(ASSIGN) $(ROOT)/Doxo_passages.tmx
	$(PY) render_sample.py

$(STAMP): $(SAMPLE) snapshot.py
	$(PY) snapshot.py
	touch $(STAMP)

free: $(STATS) $(POOL)
	$(PY) assign.py
	$(PY) render_sample.py
	$(PY) snapshot.py

test:
	cd $(ROOT) && venv/bin/python -m pytest tests/test_globasa_fast.py -q -k "slot or strict"

rust:
	cd $(ROOT) && rust/build_fast.sh

clean-cache:
	rm -rf cache
