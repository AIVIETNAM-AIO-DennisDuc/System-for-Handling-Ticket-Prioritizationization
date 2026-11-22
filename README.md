# System-for-Auto-Management-from-Messages

## Overview 
Work task messages from managers and clients often get forgotten by employees. This project receives input text from chat messages, reads and extracts work-related messages, then export reports for employees to keep track of their tasks.

## System Pipeline 
<img width="8010" height="11060" alt="AI2027_Conquer_System_Pipeline_Final drawio" src="https://github.com/user-attachments/assets/e10a0e92-ceff-4fb5-888f-443a66ade527" />

## Docs 

- Working with Text Data: https://scikit-learn.org/1.4/tutorial/text_analytics/working_with_text_data.html

In this doc, we will learn about handling with text data -> convert text to numbers with TF-IDF -> train models to predict the topic ( problem type in ticket - for the ticket prioritization project ) of each text -> evaluate the model (accuracy, precision/recall/F1, confusion matrix).

- Spam or duplicate : use **cosine_similarity + TfidfVectorizer**

- Model unsure problem : 
Probability calibration: https://scikit-learn.org/stable/modules/calibration.html

In this doc, we learn how to check whether the model's confidence scores can be trusted (e.g. 0.9 should mean ~90% correct) and how to modify them

- Report, output result : 
Streamlit ( In Module 1 - Learning Web )
