# Regional Observer PS-4 OCR Demo

This repository contains a proof-of-concept demonstrating the feasibility of performing local handwriting recognition of observer workbooks.
It integrates the following technologies:

* [OpenCV](https://github.com/opencv/opencv) for image alignment to an original document and bounding box extraction
* Huggingface [Transformers](https://huggingface.co/docs/transformers/v4.35.2/en/index) as the runtime for multiple image-to-text models
* Microsoft's [TrOCR model](https://huggingface.co/microsoft/trocr-small-handwritten) for handwriting
* A [custom fine-tune of TrOCR](https://huggingface.co/coredog64/fao-speciescode-handwritten) that can recognize FAO species codes

When the sample script is executed against the test scan, inference of 15 species samples takes approximately 1.5-2 minutes on CPU.  GPU is significantly faster (8 seconds on a GTX 5060Ti) but may be less accessible
for the sake of a demo. Memory utilization is low for this demo (roughly 1GB), so it should be possible to run this even on a low-end Nvidia consumer card such an a GTX 1050Ti.

```
INFO:regional_observer_workbook.operations:Inlier ratio: 40.00%
INFO:__main__:Loaded 15 rows from the first column
INFO:__main__:Loading FAO species code recognition model...
INFO:__main__:Performing species code inference
INFO:__main__:Loading TrOCR small model
Some weights of VisionEncoderDecoderModel were not initialized from the model checkpoint at microsoft/trocr-small-handwritten and are newly initialized: ['encoder.pooler.dense.bias', 'encoder.pooler.dense.weight']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
INFO:__main__:Performing length inference
WARNING:__main__:Unable to convert recognized length '4.3.93.93.93.93.' to integer
WARNING:__main__:Unable to convert recognized length '3.2.90' to integer
```

The file `output.csv` records the results of the run above.  The first 14 species codes are recognized correctly.  The 15th entry is the result of an empty box, something that is demonstrated by the model's low confidence score (67% compared to 98+% for the rest).  Numeric output is still a work in progress but is reasonably accurate despite the low confidence scores.

```
SKJ,0.9870,0,0.0000 # TrOCR infers length value of 4.3.93.93.93.93.
SKJ,0.9999,43,0.0335
SKJ,0.9986,44,0.0361
SKJ,0.9999,38,0.0129
YFT,1.0000,65,0.0116 # Correct length value here is 45, not 65
YFT,0.9999,40,0.0401
YFT,1.0000,53,0.0175
YFT,0.9999,47,0.0113
SKJ,0.9994,40,0.0300
SKJ,0.9980,47,0.0124 # Correct length value here is 41, not 47
BET,1.0000,102,0.0312
BET,1.0000,0,0.0398 # TrOCR incorrectly infers length value of 0 with high confidence
FAW,1.0000,0,0.0000 # TrOCR infers length value of 3.2.90
MAK,1.0000,85,0.0264
TRI,0.6649,0,0.1845 # FAO model infers `TRI` for blank space, TrOCR infers length value of 0 with high confidence
```

## Running the demo

### Prerequisites

The following prerequisites are assumed for this demonstration:

* Python 3.12
* [uv](https://docs.astral.sh/uv/) for dependency managment
* [Huggingface CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

1. Download the required models `hf download microsoft/trocr-small-handwritten` and `hf download coredog64/fao-speciescode-handwritten`.
2. Create a Python virtual environment `uv venv -p 3.12`
3. Install dependencies
    1. (GPU) `uv pip sync constraints.txt` (Assumes GPU is compatible with CUDA 12.8)
    2. (CPU) `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
    3. (CPU) `uv pip install -r requirements.txt`

### Execution

The script hard-codes the input and output files as `clc_test_scan.png` and `output.csv` (respectively).  Run the script using uv to pick up dependencies:

```bash
uv run main.py
```

As noted above, CPU inference can take up to 2 minutes.  The application will log intermediate steps as it performs species code and then length inference.  The example scan is assumed to be
a 2018 revision of the PS-4 form captured by a document scanner.  Form images captured by a camera have been tested and do not register correctly with the alignment algorithm.

The output CSV uses the schema below:

```
species_code,species_confidence,length,length_confidence
```

The confidence value for inference is the joint probability for all tokens.  The FAO species code model
should output each code as a single token, while the numeric model will output results as discrete digits that are combined into a final output.  As a consequence, digit confidence values will be lower than species codes.
