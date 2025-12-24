import os
import pandas as pd
import yaml
import logging
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from ragas.testset import TestsetGenerator
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import LlamaIndexLLMWrapper
from ragas.integrations.llama_index import evaluate

# ----- Config Logs -----
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ----- Load API Key Config -----
def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config", "openai_config_template.yaml")
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

# ----- Main Execution -----
def main():
    config = load_config()
    os.environ["OPENAI_API_KEY"] = config["openai_api_key"]

    logger.info(f"Completion Model: {config['completion_model']}")
    logger.info(f"Embedding Model: {config['embedding_model']}")

    # ----- Load PDF documents -----
    data_dir = os.path.join(os.path.dirname(__file__), "Data")
    logger.info("Loading documents from folder: Data/")
    documents = SimpleDirectoryReader(input_dir=data_dir).load_data()
    logger.info(f"Total documents loaded: {len(documents)}")

    if len(documents) == 0:
        logger.error("No documents found. Please ensure the Data/ folder contains PDFs.")
        return

    # ----- Setup LLMs for testset generation and evaluation -----
    generator_llm = OpenAI(model="gpt-3.5-turbo")
    embeddings = OpenAIEmbedding(model=config["embedding_model"])

    logger.info("Generating testset...")
    generator = TestsetGenerator.from_llama_index(
        llm=generator_llm,
        embedding_model=embeddings
    )

    testset = generator.generate_with_llamaindex_docs(documents, testset_size=5)

    if len(testset) == 0:
        logger.error("Testset generation failed.")
        return

    logger.info("Testset generated.")

    # ----- Build index and query engine -----
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()

    # ----- Define evaluation metrics -----
    logger.info("Running evaluation with RAGAS metrics...")
    evaluator_llm = LlamaIndexLLMWrapper(OpenAI(model="gpt-3.5-turbo"))

    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm),
        ContextPrecision(llm=evaluator_llm),
        ContextRecall(llm=evaluator_llm),
    ]

    ragas_dataset = testset.to_evaluation_dataset()
    results = evaluate(query_engine=query_engine, metrics=metrics, dataset=ragas_dataset)

    # ----- Export results -----
    output_csv_path = os.path.join(os.path.dirname(__file__), "evaluation_results1.csv")
    df = results.to_pandas()
    df.to_csv(output_csv_path, index=False)

    logger.info("Evaluation completed successfully.")
    logger.info(f"Results saved to: {output_csv_path}")
    print(df.head())

# ----- Run Script -----
if __name__ == "__main__":
    main()