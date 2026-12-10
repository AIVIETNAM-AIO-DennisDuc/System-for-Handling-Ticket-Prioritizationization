# System-for-Auto-Management-from-Messages

## Overview 
Work task messages from managers and clients often get forgotten by employees. This project receives input text from chat messages, reads and extracts work-related messages, then export reports for employees to keep track of their tasks.

## System Pipeline 
<img width="8010" height="9360" alt="AI2027_Conquer_System_Pipeline_Final drawio" src="https://github.com/user-attachments/assets/848fd650-a877-45fb-acf8-fe3a52aa5fe5" />


## Cách chạy

```bash
pip install -r requirements.txt
streamlit run Dashboard/Web_UI.py
python -m pytest
```

Chưa tích hợp: API LLM (`ticket_system/llm_fallback.py`) và model urgency (`ticket_system/classifiers/urgency.py`).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `Dashboard/Web_UI.py` | Giao diện |
| `ticket_system/pipeline.py` | Luồng xử lý chính |
| `ticket_system/classifiers/` | Hai model |
| `ticket_system/config.py` | Ngưỡng, SLA, team |
| `training/` | Train lại model |
| `docs/ROADMAP.md` | Kế hoạch hoàn thiện |
