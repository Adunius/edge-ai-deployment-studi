# ⚡ Edge AI Deployment & Recommendation Studio

## Опис проєкту
Цей проєкт є частиною дипломної роботи (спеціальність 123). Це ML-система для прогнозування inference-метрик нейронних мереж на гетерогенних edge-пристроях з обмеженими ресурсами. 

Система використовує ансамблеву модель (XGBoost) для zero-shot прогнозування затримки (latency) та споживання енергії, а також алгоритм дискретної оптимізації для побудови Парето-фронту (Accuracy vs Energy).

## Як запустити проєкт локально

1. **Клонуйте репозиторій:**
```bash
git clone https://github.com/adunius/edge-ai-deployment-studi.git
cd edge-ai-deployment-studi
```
2. **Встановіть залежності:**
```bash
pip install -r requirements.txt
```

3. **Запустіть веб-інтерфейс:**
```bash
streamlit run app/main.py
```

(Примітка: переконайтеся, що файл universal_xgb_model.pkl знаходиться у папці models/)