# SecondLook
Accept Patram 1.5's answer only when a second look agrees.

Patram reads the page, then reads an enhanced copy with a stricter instruction.
Matching answers are accepted, differing answers go to review, and two
"not found" answers become an abstention.

## Reproduce the reported numbers (no GPU)
    python secondlook.py replay

## Run it again (GPU)
    pip install -r requirements.txt
    export HF_TOKEN=your_token    # the model is gated
    export LOAD_4BIT=1
    python secondlook.py eval
    python secondlook.py app

Reported results used 4-bit (NF4) mode on a single Colab T4, with the
image-reading part left uncompressed.

Model: bharatgenai/Patram1.5-7B. Data: lmms-lab/DocVQA, validation split.
