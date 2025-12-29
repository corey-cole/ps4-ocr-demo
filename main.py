from __future__ import annotations
import csv
import logging
import warnings
from itertools import zip_longest

# PyTorch 2.9.1 results in warnings from the old version of transformers being used
warnings.simplefilter(action='ignore', category=FutureWarning)
import torch

from regional_observer_workbook.consts import (
    FormName,
    Revision,
)
from regional_observer_workbook.form_original import load, load_bounding_boxes
from regional_observer_workbook.operations import (
    align_to_original,
    get_cell,
    image_as_grayscale,
)
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)
import cv2


LOGGER = logging.getLogger(__name__)
NUMERIC_MODEL = "microsoft/trocr-small-handwritten"
SPECIES_CODE_MODEL = "coredog64/fao-speciescode-handwritten"

# Last row is explicitly empty
EXPECTED_RESULTS = """
SKJ,43
SKJ,43
SKJ,44
SKJ,38
YFT,45
YFT,40
YFT,53
YFT,47
SKJ,40
SKJ,41
BET,102
BET,98
FAW,32
MAK,85
,
""".strip()

# TrOCR wants to return non-numeric values, but we can tinker
# with its internal processing to limit the returned values to
# numeric only
class RestrictToDigitsLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_ids, tokenizer):
        self.allowed_ids = list(allowed_ids)
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores): # type: ignore[incompatibleMethodOverride]
        # Create a mask of -inf
        mask = torch.full_like(scores, -float("inf"))
        # Set allowed tokens to their original scores
        mask[:, self.allowed_ids] = scores[:, self.allowed_ids]
        return mask

def get_numeric_logits_processor(processor) -> LogitsProcessorList:
    allowed_chars = "0123456789."
    allowed_token_ids = []
    vocab = processor.tokenizer.get_vocab()
    for token, token_id in vocab.items():
        if all(c in allowed_chars for c in token):
            allowed_token_ids.append(token_id)
    
    # Add EOS and BOS tokens
    allowed_token_ids.append(processor.tokenizer.eos_token_id)
    allowed_token_ids.append(processor.tokenizer.bos_token_id)
    allowed_token_ids = set(allowed_token_ids)
    
    return LogitsProcessorList([
        RestrictToDigitsLogitsProcessor(allowed_token_ids, processor.tokenizer)
    ])

def load_model(model_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info(f"Using device: {device}")
    processor = TrOCRProcessor.from_pretrained(model_name, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(model_name, local_files_only=True)
    model.to(device) # type: ignore[reportArgumentType]
    return processor, model


# There's still some boilerplate between species and numeric inference,
# but as this is a proof-of-concept, it's okay to not be so DRY.
def species_inference(species_code_images) -> list[tuple[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Loading FAO species code recognition model...")
    fao_processor, fao_model = load_model(SPECIES_CODE_MODEL)
    pixel_values = fao_processor(
        images=species_code_images, return_tensors="pt"
    ).to(device).pixel_values
    LOGGER.info("Performing species code inference")
    return_dict = fao_model.generate( # type: ignore[reportArgumentType]
        pixel_values,
        output_scores=True,
        return_dict_in_generate=True,
    )

    ids = return_dict["sequences"] # type: ignore[reportArgumentType]
    scores = return_dict.get("sequences_scores", None)  # Safely get scores

    generated_texts = fao_processor.batch_decode(ids, skip_special_tokens=True)

    # Output is list of tuples, where first item in the tuple is FAO species code
    # second item is confidence
    results = []
    if scores is not None:
        for text, score in zip(generated_texts, scores):
            confidence = torch.exp(score)
            results.append((text, confidence.item()))
    else:
        for text in generated_texts:
            # Without a score from the model, set it to 0% confidence
            results.append((text, 0.0))
    return results


def length_inference(length_images) -> list[tuple[int, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Loading TrOCR small model")
    processor, model = load_model(NUMERIC_MODEL)
    logits_processor = get_numeric_logits_processor(processor)
    pixel_values = processor(images=length_images, return_tensors="pt").to(device).pixel_values
    LOGGER.info("Performing length inference")
    # NOTE: Given the short sequences (2-3 digits), we could probably up the number of beams
    # Leaving that as a later exercise
    return_dict = model.generate( # type: ignore[reportArgumentType]
        pixel_values,
        output_scores=True,
        logits_processor=logits_processor,
        max_new_tokens=10,
        num_beams=3,  # TrOCR doesn't use BEAM search by default
        return_dict_in_generate=True,
    )
    ids = return_dict["sequences"] # type: ignore[reportArgumentType]
    scores = return_dict.get("sequences_scores", None)  # Safely get scores

    # NOTE: This implementation expects that the numbers being output are roughly the same
    # length.  This is valid for the PS-4, where sample data will be between 1 and 3 digits long
    # and mainly cluster around 2 digits.  The confidence score provided in the output is the 
    # joint probability of the individual numbers.  As numeric sequences get longer, multiplying out
    # the joint probability results in a lower overal confidence even if the model is extremely confident
    # in each number.
    #
    # The alternative is to use the average confidence by getting the `scores` property of `return_dict`
    # and using softmax and np.mean to get the probability of each token in the output.

    generated_texts = processor.batch_decode(ids, skip_special_tokens=True)

    # Output is list of tuples, where first item in the tuple is length
    # second item is confidence.
    results = []
    if scores is not None:
        for text, score in zip(generated_texts, scores):
            # Any leading periods are likely due to image noise
            text = text.lstrip('. ')
            # Convert recognized output to an integer
            try:
                # Observer may have entered a float, but we want to guarantee int
                length_value = int(float(text))
                confidence = torch.exp(score)
                results.append((length_value, confidence.item()))
            except ValueError:
                LOGGER.warning(f"Unable to convert recognized length '{text}' to integer")
                # If we couldn't get numeric input, give a zero with zero confidence
                results.append((0, 0.0))
    else:
        for text in generated_texts:
            # Without a score from the model, set it to 0% confidence
            results.append((text, 0.0))
    return results


def main() -> None:
    # As this is a hard-coded demo, we'll leave configuring this as an exercise for the reader
    original = load(revision=Revision.v2018, form_name=FormName.PS4)
    bbox_grid = load_bounding_boxes(
        revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
    )
    # This specific scan_image has already been tested (elsewhere) as having reasonable alignment
    # and bounding box output
    scan_image = image_as_grayscale(cv2.imread("clc_test_scan.png"))
    if scan_image is None:
        raise ValueError("Unable to load sample image")
    # Scan has been aligned to enable use of "get_cell" method from library
    scan_image = align_to_original(
        scan_image,
        original,
        max_features=1500,
        keep_percent=0.2,
    )
    # TrOCR expects an RGB image, so convert the entire image back to RGB in one go
    scan_image = cv2.cvtColor(scan_image, cv2.COLOR_GRAY2RGB)
    # Get rows 0-14 by column (for column 0 and column 1)
    # Because we can't guarantee that these images are exactly the same size, we can't use `np.stack`
    # instead we have to create a python list
    species_code_images = []
    length_images = []
    max_row = 15  # Change this to 15 after debugging
    for i in range(max_row):
        species_cell = get_cell(i, 0, scan_image, bbox_grid)
        length_cell = get_cell(i, 1, scan_image, bbox_grid)
        # Remove 5 pixels of the left and right edges of the numeric input
        # cell to avoid the line accidentally being recognized as a "1"
        length_cell = length_cell[:,5:-5]
        # Could write image bytes to disk using PIL if desired
        species_code_images.append(species_cell)
        length_images.append(length_cell)

    LOGGER.info(f"Loaded {len(species_code_images)} rows from the first column")

    # Perform inference on the 15 column 0 cells with the species code model
    # NOTE: We're doing this on CPU by default.  GPU would be significantly faster, but
    # on a i7-1185G7, it's only about a minute to perform inference for 15 cells
    species_results = species_inference(species_code_images)
    # Perform inference on the 15 column 1 cells with the numeric model
    length_results = length_inference(length_images)

    # CSV output
    # species_code,species_confidence,length,length_confidence
    with open('output.csv', 'w', newline='') as csvfile:
        resultswriter = csv.writer(csvfile)
        for (species_code, species_conf), (length, length_conf) in zip_longest(species_results, length_results, fillvalue=(None, 0.0)):
            resultswriter.writerow([species_code, f"{species_conf:.4f}", length, f"{length_conf:.4f}"])
    return


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
