# Repository plan

## Public-facing goal
Create a clean, reproducible repository that mirrors the workflow described in the manuscript:

1. dataset intake
2. baseline preprocessing
3. 4× UltraSharp super-resolution preprocessing
4. CNN training and evaluation
5. XAI generation
6. statistical analysis
7. figure generation and release assets

## What to upload first
- final README
- exact dataset split CSV files
- environment file or exact package versions
- training / evaluation scripts
- sample outputs for one baseline model and one SR model
- citation metadata

## What to add before publication
- trained model checkpoints or a download link
- instructions for obtaining the Kaggle dataset
- precise path conventions
- exact commands used in the paper
- de-identified survey assets only if ethically shareable

## Suggested GitHub sections
- Overview
- Dataset
- Methods
- Results
- XAI examples
- Reproducibility
- Citation
- Limitations

## Important wording for the repo
Avoid claiming:
- patient-wise split verification
- full release of private clinical annotations
- availability of all manuscript assets if they are not uploaded yet
