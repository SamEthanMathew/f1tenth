# Thin wrappers so every stage has one obvious command.
CONFIG_DATA    ?= configs/data/track_default.yaml
CONFIG_TEACHER ?= configs/teacher/alpamayo2.yaml
CONFIG_STUDENT ?= configs/student/tinydrive.yaml
RUN            ?= dev

.PHONY: doctor extract label pack train eval export test clean-runs

doctor:  ; ./scripts/doctor.sh
extract: ; ./scripts/01_extract.sh $(CONFIG_DATA)
label:   ; ./scripts/02_label.sh   $(CONFIG_TEACHER)
pack:    ; ./scripts/03_pack.sh    $(CONFIG_DATA)
train:   ; ./scripts/04_train.sh   $(CONFIG_STUDENT) $(RUN)
eval:    ; ./scripts/05_eval.sh    $(RUN)
export:  ; ./scripts/06_export.sh  $(RUN)
test:    ; pytest -q

clean-runs:
	@echo "removing runs/ and checkpoints/ for RUN=$(RUN)"
	rm -rf runs/$(RUN) checkpoints/$(RUN)
