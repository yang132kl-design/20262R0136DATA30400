# DATA304 final project

**Name:** Donggyu Yang  
**Student ID:** 2022340032  

## Overview
This repository contains the reproducible code for matching e-commerce user reviews to catalog products using a hybrid retrieval pipeline. 

## Repository Structure
```text
.  
├── main.py                         # End-to-end training, encoding, BM25, and hybrid retrieval  
├── utils.py                        # JSON loading, text cleaning, and NLTK tokenization  
├── requirements.txt                # Python dependencies  
├── run.sh                          # Shell script to install packages and reproduce results  
├── README.md  
├── final_project_2022340032.ipynb  # jupyter notebook file to reproduce results  
├── final_project_2022340032.pdf    # final report  
└── project_release/                # Place provided dataset files here (not uploaded to GitHub)  
                ├── catalog.json  
                ├── train_gold.json  
                └── test_queries.json  
```

## How to Reproduce
Download the dataset through https://drive.google.com/drive/folders/1J1tu6-3BwDgB4CQBpF8TsLKH8QyFw_zz?usp=sharing.  
catalog.json, train_gold.json, test_queries.json should be included in the project_release/ directory.  

Use the shell script, or execute the line below step by step  

```bash
pip install -r requirements.txt  
python main.py  
```

The alternative way is running the code in final_project_2022340032.ipynb after installing the required dependencies.  

After execution, the final submission file will be generated at:  
project_release/2022340032_final.csv   

