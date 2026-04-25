Joint ABSA Web App

Quick start

1) Open terminal in this folder:
   c:\Workspace\ML Applications\absa\joint-learning_absa\JL_ABSA

2) Install dependencies:
   pip install -r requirements.txt

   If you have not installed project dependencies in root folder yet:
   pip install -r ../requirements.txt

3) Run app:
   streamlit run app.py

Notes

- Default model path is prefilled to:
  ../models/absa_joint-learning_v1/content/artifacts_t4_ate_focus_v2/best

- If your checkpoint is elsewhere, change Model directory in the sidebar.

- Input mode supports:
  - Single sentence inference
  - Batch CSV inference (requires column name: Sentence)

- Explainability mode:
   - Integrated Gradients attribution for each predicted aspect
   - Token-level contribution scores and visualization
