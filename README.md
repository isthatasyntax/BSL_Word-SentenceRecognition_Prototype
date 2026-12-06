# BSL Sign Recognition

Recognises British Sign Language (BSL) signs from an ordinary webcam and turns
them into English sentences, live, on a laptop.

Zaid Darsot. Continues my BSc dissertation *Sign Language Translator*
(University of Wolverhampton).

**Signs:** ME, LOVE, YOU, COFFEE, TEA, YES
**Sentences:** *I love you*, *Do you love coffee?*, *Do you love tea?*, *I love tea*, *I love coffee*

There are three things you can do:

1. [Try it](#1-try-it): sign in front of your webcam and watch it recognise you
2. [Take the test](#2-take-the-test): sign sentences on cue and get a score
3. [Make your own dataset and train it](#3-make-your-own-dataset-and-train-it): record yourself and train a model on your own signing

---

## Setup (once)

You need a computer with a webcam and **Python 3.10**.

1. Open a terminal in this folder. On Windows: open the folder in File Explorer,
   click the address bar, type `cmd` and press Enter.
2. Create a virtual environment and install the requirements.

   Windows:

   ```
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   Mac / Linux:

   ```
   python3.10 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

You should see `(.venv)` at the start of the prompt. Next time, just run the
`activate` line. Run every command below from this folder.

---

## 1. Try it

```
python -m scripts.live_demo
```

A window opens showing your webcam with landmarks drawn on your body and hands.

1. Sit back so your head, shoulders and hands are in view, hands resting in your lap.
2. Make one sign, then rest your hands for a moment before the next:
   - **ME:** point to your own chest
   - **LOVE:** cross both arms over your chest
   - **YOU:** point towards the camera
3. After the third sign, **"I love you"** appears in green.

The top-left shows what the model is seeing and the signs accepted so far. Each
sign appears about half a second to a second after you make it.

**Keys** (click the video window first): `D` shows the top three guesses, `C`
clears the sentence, `Q` quits.

> **Black window or "Could not open camera"?** In `config.py`, change
> `CAMERA_INDEX = 1` to `0`, save, and try again.

---

## 2. Take the test

The test shows you sentences to sign and scores how many the system gets right.

```
python -m scripts.live_test --signer yourname
```

1. The window shows a sentence, for example **"Do you love coffee?"** with the
   signs **YOU LOVE COFFEE** underneath. Press `Space` to begin.
2. A **3-2-1** countdown runs. Then sign the sentence, resting briefly between signs.
3. The attempt is marked **CORRECT** or **WRONG** and shows what was recognised.
   After 3 seconds the next sentence starts by itself.
4. There are 50 attempts (5 sentences x 10), in random order. For a quicker test,
   add `--trials 5`.

Keys: `P` pauses, `R` redoes the last attempt, `Q` stops early.

When you finish, your score is printed: how many sentences were exactly right,
your score for each sentence, and which signs were missed or misread. Every
attempt is also saved in `logs/live_test/`.

My own score was **47 out of 50 (94%)**.

---

## 3. Make your own dataset and train it

The included model has only seen me sign, so it may struggle with your version
of some signs. Recording yourself and training on it fixes that.

### Step 1: Record yourself

```
python -m scripts.record --session day1
```

1. Check the start screen says your body and both hands are in view, then click **Start**.
2. The screen shows which sign to make next and counts down. When the red border
   appears, make the sign once, then return your hands to rest.
3. Each sign is recorded 10 times in a row, including **NOTHING** (just rest,
   scratch your face or shift about, so the model learns what "no sign" looks like).
4. After each clip it shows how well your hands were tracked. If a clip went
   wrong, press `R` to redo it.

A full recording takes about 20 minutes (3 rounds). For a shorter one, add
`--rounds 1` (about 7 minutes). `P` pauses and `Q` stops; run the same command
again to carry on where you left off.

### Step 2: Record again in different conditions

```
python -m scripts.record --session day2
```

Change something: clothes, lighting, glasses or how you sit. The more varied
your recordings, the better the model copes with new situations. Two recordings
are enough to start; more is better.

### Step 3: Check your recordings

```
python -m scripts.check_data
```

Shows how many clips you have for each sign and how well your hands were
tracked. Any clip where your hands were mostly missed is listed, so you can
re-record it.

### Step 4: Train your model

```
python -m scripts.train
```

Takes about 3 to 5 minutes and prints how accurate the model is. Your model is
saved to `models/`, and from now on the demo and the test use it.

### Step 5: See how it does

Go back to [Try it](#1-try-it) or [Take the test](#2-take-the-test) and compare
your score with the included model's.

To switch back to the included model, delete the two files in `models/` (keep
the `pretrained` folder).

---

## How it works

1. **MediaPipe** finds the positions of your body, hands and face in each frame.
2. These are turned into 120 measurements per frame, taken relative to your own
   body, so it doesn't matter where you sit or how far you are from the camera.
3. A small neural network looks at the last 2.5 seconds and decides which sign
   you made.
4. A sign is accepted once it is recognised confidently three times in a row,
   and the signs are matched to a sentence.

## Reading the code

Start with `config.py`, where every setting lives, then:

1. `bslr/features.py`: how landmarks become body-relative measurements
2. `bslr/model.py`: the network
3. `bslr/recognizer.py`: how a stream of predictions becomes accepted signs
4. `scripts/train.py`: the training flow

## Known limitations

- Trained on one signer, so accuracy drops for a new person (80-87% for my second signer)
- Signs need a short rest between them; fluent signing isn't supported yet
- Each sign appears 0.5-1 s after it is made
- Mouthing and facial grammar aren't used yet

## Folder layout

```
config.py              settings (camera, thresholds, sentences)
bslr/                  core code
scripts/
  live_demo.py         1. try it
  live_test.py         2. take the test
  record.py            3. record yourself
  check_data.py        3. check your recordings
  train.py             3. train your model
data/                  your recordings (created when you record)
models/                your trained model
models/pretrained/     the included model
results/               my own test log and results
```

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Black window / camera won't open | Change `CAMERA_INDEX` in `config.py` (try 0, 1, 2) |
| `No module named 'bslr'` or `'config'` | Run commands from this folder, as `python -m scripts.<name>` |
| `pip install` fails on MediaPipe | Check `python --version` shows 3.10 |
| "No recordings found" | Record yourself first (part 3, step 1) |
| Signs not being picked up | Rest your hands between signs and hold each sign a little longer |

## Data and ethics

My recordings are not included because they contain video of people's faces.


