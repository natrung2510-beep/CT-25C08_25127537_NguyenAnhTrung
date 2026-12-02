## 3 Exercises

Use a notebook to present the process of building **MyTravelHelper**, a travel assistant application that uses free Hugging Face models running locally (the `transformers` library) to analyze text and **Streamlit** to build its user interface. The exercise uses only free services; there is no need to buy credits or upgrade your account. The notebook must include the following:

- Objectives and requirements analysis.
- A description of the overall architecture (pipeline diagram).
- The environment setup process: installing the libraries (`transformers`, the CPU build of `torch`, `streamlit`) and downloading the models to your machine.
- An introduction to the models to be used (model name, Task, supported languages, size, reasons for the choice) and how to find these models with `huggingface_hub`.
- Basic testing of the environment setup by trying out each model on sample data.
- Running the application (a Streamlit interface for entering text and displaying the analysis results), with basic testing of how it works and of the extended features (if any).

**Advanced tasks (2 points each):**

- Analyze the sentiment of travel reviews, including aspect-based analysis, e.g., price, service, rooms, food.
- Classify intents and extract entities from user requests.
- Detect the topics mentioned in travel reviews.
- Deploy the application to Streamlit Community Cloud (free) and record the link to the application in the notebook.

The submission includes: the notebook, the Python source files (`.py`), separate modules (if any), and a `requirements.txt` file listing the libraries to install. Do not submit the downloaded model files (the cache folder); the models will be downloaded again when the application runs.

---

## 4 Guides

- **Free resources (used in the exercise):**
  - Tasks: <https://huggingface.co/tasks>
  - List of models: <https://huggingface.co/models>
  - Searching for models with `huggingface_hub`: <https://huggingface.co/docs/huggingface_hub/guides/search>
  - Pipelines in the `transformers` library: <https://huggingface.co/docs/transformers/pipeline_tutorial>
  - Streamlit: <https://docs.streamlit.io/>
  - Streamlit Community Cloud: <https://docs.streamlit.io/deploy/streamlit-community-cloud>

- **Paid services (research only):**
  - Pricing: <https://huggingface.co/pricing>
  - Inference Providers: <https://huggingface.co/docs/inference-providers/index>
  - Inference Providers pricing: <https://huggingface.co/docs/inference-providers/pricing>
  - InferenceClient: <https://huggingface.co/docs/huggingface_hub/guides/inference>
  - Access Token: <https://huggingface.co/docs/hub/security-tokens>
  - Account Billing page: <https://huggingface.co/settings/billing>
  - Spaces: <https://huggingface.co/docs/hub/spaces>

- **Note:** Free accounts currently have no monthly credits for Inference Providers (you need to buy credits or upgrade to PRO; the PRO plan includes $2 of credits per month). Creating a new Space that runs on compute (Gradio, Docker) also requires a paid plan; Free accounts can only create Static Spaces and at most 2 Gradio Spaces running on ZeroGPU. These policies may change, so check the Pricing page again when doing the exercise.
- **Note:** Searching for models with `huggingface_hub` and downloading public models do not require an Access Token. On the first run, the pipeline downloads the model and stores it in the cache folder (`~/.cache/huggingface` by default); choose small models (`DistilBERT`, `mDeBERTa-base`, ...) so that they can run on a CPU, and use `@st.cache_resource` so that Streamlit loads each model only once.
- **Note:** Reviews and requests written in Vietnamese require multilingual models, e.g., `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` for Zero-Shot Classification; many popular models support English only.
- **Note:** Applications on Streamlit Community Cloud are connected to a GitHub repository and have limited memory (about 2.7 GB of RAM according to Streamlit's documentation), so choose small models and declare all required libraries in `requirements.txt`.