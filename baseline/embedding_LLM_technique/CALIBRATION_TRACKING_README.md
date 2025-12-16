# Calibration Tracking and Cost Analysis

## Overview

The `embedding_llm.ipynb` notebook has been enhanced to track and save detailed information about each LLM API call made during the threshold calibration process. All results are organized in a `calibration/` folder.

## Changes Made

### 1. Enhanced `query_reference_model()` Function
- **Previously**: Returned only a binary label (0 or 1)
- **Now**: Returns a comprehensive dictionary containing:
  - `label`: Binary classification (1 = matches predicate, 0 = doesn't match)
  - `response`: Full LLM response text
  - `input_tokens`: Number of input tokens used
  - `output_tokens`: Number of output tokens generated
  - `cost`: Cost in USD for that single call
  - `status`: "success" or "error"

### 2. New `get_llm_call_cost()` Function
Calculates the cost of each LLM API call based on:
- Model name (gpt-4o, gpt-4-turbo, gpt-4)
- Token counts from the API response
- Current pricing (as of December 2024):
  - gpt-4o: $0.005 per 1K input tokens, $0.015 per 1K output tokens
  - gpt-4-turbo: $0.01 per 1K input, $0.03 per 1K output
  - gpt-4: $0.03 per 1K input, $0.06 per 1K output

### 3. Enhanced `calibrate_threshold()` Function
- Added `output_dir` parameter (defaults to `"./calibration"`)
- Automatically creates the calibration folder if it doesn't exist
- Tracks all LLM responses, including errors
- Saves detailed response data to CSV:
  - **File**: `llm_responses_{predicate}.csv`
  - **Contains per-image**: image index, path, predicate, LLM response, label, token counts, cost, status
- Displays and tracks total cost for each calibration
- Returns cost information in the result dictionary

### 4. Updated Cell 3 (Main Execution)
- Sets `CALIBRATION_DIR = "./calibration"` for centralized result storage
- Passes `output_dir` parameter to `calibrate_threshold()` for all queries
- Creates comprehensive calibration summary with costs:
  - **File**: `calibration/calibration_summary.csv`
  - **Contains**: predicate, threshold, AUC-ROC, LLM agreement %, response count, total cost per query
- Generates cost report:
  - **File**: `calibration/cost_report.csv`
  - **Contains**: total cost, number of queries, average cost per query, model name, sample size
- Saves ROC curves visualization:
  - **File**: `calibration/roc_curves.png`
- Prints summary of all saved files at completion

## Output Structure

After running the calibration pipeline, the following files are created:

```
calibration/
├── llm_responses_images_of_airplanes.csv          # LLM responses for query 1
├── llm_responses_a_cat_or_a_dog.csv               # LLM responses for query 2
├── llm_responses_construction_workers_without_.csv # LLM responses for query 3
├── calibration_summary.csv                         # Summary of all calibrations with costs
├── cost_report.csv                                 # Overall cost analysis
└── roc_curves.png                                  # ROC curve visualizations
```

## CSV File Details

### `llm_responses_*.csv`
| Column | Description |
|--------|-------------|
| `image_index` | Index of the image in the repository |
| `image_path` | Full path to the image file |
| `predicate` | Natural language predicate tested |
| `llm_response` | Text response from the LLM ("YES", "NO", or error message) |
| `llm_label` | Binary label (1 or 0, None on error) |
| `input_tokens` | Tokens used for the prompt |
| `output_tokens` | Tokens used for the response |
| `cost_usd` | Cost in USD for this single API call |
| `status` | "success" or "error" |

### `calibration_summary.csv`
| Column | Description |
|--------|-------------|
| `predicate` | Natural language predicate |
| `calibrated_threshold` | Optimal threshold from ROC curve analysis |
| `auc_roc` | Area under ROC curve (0-1, higher is better) |
| `llm_agreement` | % agreement between embeddings and LLM |
| `num_responses` | Number of LLM responses collected |
| `total_cost_usd` | Total cost for this query's calibration |

### `cost_report.csv`
| Column | Description |
|--------|-------------|
| `metric` | "Total Calibration Cost" |
| `value_usd` | Total cost across all queries |
| `num_queries` | Number of predicates calibrated |
| `avg_cost_per_query` | Average cost per predicate |
| `reference_model` | LLM model used (e.g., "gpt-4o") |
| `sample_size_per_query` | Number of images sampled per predicate |

## Usage Example

### Basic Usage (Automatic)
```python
# Just run the notebook cells in order
# All calibration results are automatically saved to calibration/
```

### Custom Calibration
```python
# Use the interactive function to calibrate a custom predicate
custom_results = filter_by_custom_predicate_auto(
    "images of red cars", 
    sample_size=50
)

# Access results
results_df = custom_results["results"]
cost = custom_results["calibration"]["total_cost"]
print(f"Calibration cost: ${cost:.4f}")
```

## Cost Tracking Benefits

1. **Transparency**: See exactly how much each LLM query costs
2. **Budget Planning**: Track total calibration costs for future planning
3. **Per-Image Analysis**: Identify which images took more tokens (e.g., complex images)
4. **Model Comparison**: Compare costs between different reference models
5. **Optimization**: Identify opportunities to reduce costs (e.g., smaller sample sizes)

## Example Output

When you run the calibration pipeline, you'll see:

```
======================================================================
THRESHOLD CALIBRATION AND FILTERING PIPELINE
======================================================================

======================================================================
Processing Query: images of airplanes
======================================================================

THRESHOLD CALIBRATION
======================================================================
Sampling 100 images for calibration...
Using reference model: gpt-4o

Querying gpt-4o for ground truth labels...
[====100/100====]

Saved 100 LLM responses to ./calibration/llm_responses_images_of_airplanes.csv
Total cost for calibration: $0.0342

Calibration Results:
  - AUC-ROC: 0.8932
  - Optimal Threshold: 0.5234
  - True Positive Rate: 0.9200
  - False Positive Rate: 0.0800
  - Total Cost: $0.0342
  - Agreement with LLM: 89.00%

...

======================================================================
CALIBRATION COMPLETE
======================================================================
Results saved to: ./calibration/
  - llm_responses_*.csv: Individual LLM responses and costs per image
  - calibration_summary.csv: Thresholds and metrics for each query
  - cost_report.csv: Total cost analysis
  - roc_curves.png: ROC curve visualizations (if matplotlib available)
```

## Notes

- **Error Handling**: Failed LLM calls are tracked with status="error" and cost=0
- **Token Counting**: Accurate token counts come directly from the OpenAI API response
- **Pricing**: Update the `get_llm_call_cost()` function if OpenAI pricing changes
- **Scalability**: The tracking system efficiently handles any number of predicates and sample sizes
