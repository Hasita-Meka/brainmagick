
#!/bin/bash

# Snapshot the project into the course repo (branch main) and keep the fork (branch project) in sync.

P=/courses/CS7150.202710/students/meka.ha

REPO=${1:-cs7150-brennan-eeg-decoding}

cd $P/brainmagick || exit 1

NEW=$(git remote get-url origin | sed -E "s#/brainmagick(\.git)?\$#/$REPO.git#")

git remote get-url course >/dev/null 2>&1 || git remote add course "$NEW"

echo "course remote: $(git remote get-url course | sed -E 's#//[^@/]+@#//#')"

git ls-remote course >/dev/null || { echo "STOP: can't reach the new repo. Is it created, and can this login push to it?"; exit 1; }



# 1. Cluster files that live outside the repo: job scripts, job logs, per-run histories

mkdir -p cluster/jobs

cp -r $P/jobs/. cluster/jobs/

L=$(du -sm $P/logs | cut -f1)

if [ "$L" -le 40 ]; then mkdir -p cluster/logs && cp -r $P/logs/. cluster/logs/

else tar czf cluster/slurm_logs.tar.gz -C $P logs

  if [ $(stat -c%s cluster/slurm_logs.tar.gz) -gt 45000000 ]; then rm cluster/slurm_logs.tar.gz; echo "job logs too big even compressed; left out"; fi

fi

XPS=$(ls -d outputs/xps 2>/dev/null || find $P -maxdepth 4 -path "$P/envs" -prune -o -type d -name xps -print 2>/dev/null | head -1)

if [ -n "$XPS" ]; then

  mkdir -p cluster/xps

  (cd "$XPS" && find . -maxdepth 2 -type f -size -5M \( -name '*.json' -o -name '*.log*' -o -name '*.csv' -o -name '*.txt' \) -exec cp --parents {} $P/brainmagick/cluster/xps/ \;)

  echo "run folders copied from $XPS: $(ls cluster/xps | wc -l)"

else echo "no dora xps folder found; run histories left out"; fi



# 2. A project header for the README (added once, above the upstream README)

grep -q 'CS 7150 project' README.md || { cat - README.md > README.tmp <<'MD'

# CS 7150 project: reproducing and extending Défossez et al. (2023) on Brennan EEG



Hasita Meka and Ardhra Ann Denny, Northeastern University, CS 7150 Deep Learning (Fall 2026).



This repository is a fork of [facebookresearch/brainmagick](https://github.com/facebookresearch/brainmagick), the code for Défossez et al. (2023), "Decoding speech perception from non-invasive brain recordings", *Nature Machine Intelligence*. Our work is on this branch:



- **Reproduction** of the Brennan and Hale (2019) EEG column of Tables 2 and 3. Tag `reproduction` marks the code used for those runs.

- **Extension:** loudness-matched lineups, asking how much of the decoder's accuracy survives when the wrong candidates have a loudness contour similar to the right one. Predictions were committed before the results (tag `predictions-v1`).



| Folder | Contents |

| --- | --- |

| `ext/` | Extension code: step zero, lineups, anchors, metrics, read-out, repo hooks |

| `bm/` | The upstream package, plus our envelope target in `bm/features/audio.py` |

| `notes/` | Code notes, committed predictions, word and window tables |

| `results/` | Read-out files (reports, figures, logs); large score and feature arrays are not included |

| `cluster/` | Slurm job scripts, job logs and per-run histories from Northeastern's Explorer cluster |

| `tests/`, `demo/` | Synthetic checks for the extension code; the interactive demo (in progress) |



Not included: the Brennan EEG data (Deep Blue, record bg257f92t), the preprocessing cache, model checkpoints, and arrays over 20 MB. The upstream license (CC BY-NC 4.0) applies.



The upstream README follows.



---



MD

mv README.tmp README.md; git add README.md; }



# 3. Stage code, notes, small results and the cluster files

for d in ext notes tests demo bm STARTER.md; do [ -e "$d" ] && git add "$d"; done

[ -d notes_raw ] && git add -f notes_raw

git add -f cluster

find results -maxdepth 1 -type f -size -20M -not -name 'Y_*' -print0 | xargs -0 -r git add -f



# 4. Checks: no tokens anywhere in the tree, nothing over 50 MB in this commit

if git grep --cached -IlE 'hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}'; then

  echo "STOP: the files above look like they contain a token"; git reset -q; exit 1; fi

BIG=$(git diff --cached --name-only | while read -r f; do [ -f "$f" ] && [ $(stat -c%s "$f") -gt 50000000 ] && echo "$f"; done)

[ -n "$BIG" ] && { echo "STOP: over 50 MB: $BIG"; git reset -q; exit 1; }

echo "staged: $(git diff --cached --name-only | wc -l) files, $(git diff --cached --name-only -z | du -ch --files0-from=- 2>/dev/null | tail -1 | cut -f1)"



# 5. Commit, then push the fork and the course repo (with tags)

git commit -q -m "Snapshot: README header, job scripts, job logs, run histories, notes and current results" || echo "nothing new to commit"

git config remote.course.push refs/heads/project:refs/heads/main

git push -q origin project && echo "fork updated"

git push -q course project:main && git push -q course --tags && echo "course repo pushed: main plus tags"

git log --oneline -1

