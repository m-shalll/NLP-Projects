---
task_categories:
- text-classification
- question-answering
- token-classification
- summarization
- text2text-generation
- text-generation
tags:
- code
- python
- flytech
- cleaned
- instructional
- dataset 25k
- text2code
- code2text
- behavioral
- codegeneration
- trending
- programming
size_categories:
- 1M<n<10M
---
### <span style="color:#307090">License</span>
<span style="color:darkorange">MIT</span>

<hr style="height:1px;border:none;color:#333;background-color:#444;" />

## <span style="color:darkcyan">This is a Cleaned Python Dataset Covering 25,000 Instructional Tasks</span>

### <span style="color:#307090">Overview</span>

The dataset has 4 key features (fields): <b><span style="color:#205070">instruction</span></b>, <b><span style="color:#205070">input</span></b>, <b><span style="color:#205070">output</span></b>, and <b><span style="color:#205070">text</span></b>.  
<span style="color:darkcyan">It's a rich source for Python codes, tasks, and extends into behavioral aspects.</span>

<hr style="height:1px;border:none;color:#333;background-color:#444;" />

### <span style="color:#307090">Dataset Statistics</span>

- **Total Entries**: <span style="color:darkmagenta">24,813</span>
- **Unique Instructions**: <span style="color:darkmagenta">24,580</span>
- **Unique Inputs**: <span style="color:darkmagenta">3,666</span>
- **Unique Outputs**: <span style="color:darkmagenta">24,581</span>
- **Unique Texts**: <span style="color:darkmagenta">24,813</span>
- **Average Tokens per example**: <span style="color:darkmagenta">508</span>

### <span style="color:#307090">Features</span>

- `instruction`: The instructional task to be performed / User input
- `input`: Very short, introductive part of AI response or empty
- `output`: Python code that accomplishes the task
- `text`: All fields combined together

<hr style="height:1px;border:none;color:#333;background-color:#444;" />

### <span style="color:#307090">Usage</span>

<span style="color:darkcyan">This dataset can be useful for:</span>

- <span style="color:#607090">Code generation tasks</span>
- <span style="color:#607090">Natural Language Understanding models specialized in coding languages</span>
- <span style="color:#607090">Behavioral analysis based on the given tasks and codes</span>
- <span style="color:#607090">Educational purposes to understand coding styles and task variations</span>

<span style="color:darkcyan">To load the dataset, one can use the following snippet:</span>

```python
# Double-check if there is ~25k examples instead of almost 50k (HF thinks jsonl and json are two different datasets)

from datasets import load_dataset

dataset = load_dataset('flytech/python-codes-25k', split='train')

# One can map the dataset in any way, for the sake of example:
dataset = dataset.map(lambda example: {'text': example['instruction'] + ' ' + example['input'] + ' ' + example['output']})['text']
# Remember that you don't need to map if the dataset has a "text" field already:)
```

### <span style="color:#307090">Access & Contributions</span>

<span style="color:#887844">Feel free to use this dataset as per the MIT license. Contributions to enhance or expand the dataset are welcome. The dataset can also be found on kaggle, under the same name but from different author.</span>