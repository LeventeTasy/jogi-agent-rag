import os
import time
from deepeval.models import GeminiModel, AzureOpenAIModel
from deepeval.test_case import LLMTestCase
from deepeval.test_case import LLMTestCaseParams
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    SummarizationMetric,
    ToxicityMetric,
    BiasMetric,
    ContextualRecallMetric,
    GEval
)
from dotenv import load_dotenv
import os
import json
import pandas as pd
from pathlib import Path

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("BASE_URL")

is_ground_truth = True


def evaluate_multi_agent_system(input_text, actual_output, retrieval_context, ground_truth: str | None = None):
    global is_ground_truth
    """
    MODEL_NAME = "gemini-flash-lite-latest"

    model = GeminiModel(
        model=MODEL_NAME,
        api_key=API_KEY,
        temperature=0
    )"""

    model = AzureOpenAIModel(
        model="gpt-5-mini",
        deployment_name="gpt-5-mini",
        api_key=API_KEY,
        api_version="2025-01-01-preview",
        base_url=BASE_URL,
        temperature=0.5
    )

    faithfulness = FaithfulnessMetric(threshold=0.5, model=model)
    answer_relevancy = AnswerRelevancyMetric(threshold=0.5, model=model)
    context_relevancy = ContextualRelevancyMetric(threshold=0.5, model=model)

    if is_ground_truth:
        contextual_recall = ContextualRecallMetric(threshold=0.5, model=model)
        legal_correctness = GEval(
            name="Legal Correctness",
            criteria=("Értékeld, hogy az actual_output jogilag ugyanarra a következtetésre jut-e, mint az expected_output szakértői válasz. A stílus, a hossz és a megfogalmazás eltérése nem hiba"),
            evaluation_steps=[
                "Azonosítsd a szakértői válasz fő jogi következtetését.",
                "Ellenőrizd, hogy az actual_output ugyanazt a következtetést adja-e.",
                "Ellenőrizd a lényeges feltételeket, kivételeket és határidőket.",
                "Büntesd az ellentmondást a szakértői válasszal és a kitalált jogszabály-hivatkozást.",
                "Ne büntesd a hosszabb, részletesebb magyarázatot, ha jogilag helyes.",],
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,],
            threshold=0.5,
            model=model,
        )

    """
    coherence = GEval(
        name="Coherence",
        criteria="Determine how logically connected, flowy and coherent the actual output is.",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.5,
        model=model
    )"""

    try:
        if not is_ground_truth:
            test_case = LLMTestCase(
                input=input_text,
                actual_output=actual_output,
                retrieval_context=retrieval_context
            )
            metrics = [faithfulness, answer_relevancy, context_relevancy]
            metric_names = ["Faithfulness", "Answer_Relevancy", "Context_Relevancy"]

        else:
            test_case = LLMTestCase(
                input=input_text,
                actual_output=actual_output,
                retrieval_context=retrieval_context,
                expected_output=ground_truth
            )

            metrics = [faithfulness, answer_relevancy, context_relevancy, contextual_recall, legal_correctness]
            metric_names = ["Faithfulness", "Answer_Relevancy", "Context_Relevancy", "Contextual_Recall", "Legal_Correctness"]

        for metric, metric_name in zip(metrics, metric_names):
            metric.measure(test_case)

            try:
                print(metric_name + ": " + str(metric.score))
                print(metric_name + ": " + str(metric.reason))
            except:
                print("Hiba a kiiratásnál!")

    except TypeError:
        test_case = LLMTestCase(
            input=input_text,
            actual_output=actual_output,
            retrieval_context=None
        )

        metrics = [
            answer_relevancy
        ]

        metric_names = ["Answer_Relevancy"]

        for metric, metric_name in zip(metrics, metric_names):
            metric.measure(test_case)

            try:
                print(metric_name + ": " + str(metric.score))
                print(metric_name + ": " + str(metric.reason))
            except:
                print("Hiba a kiiratásnál!")

    if not ground_truth:
        results = {
                "Faithfulness": faithfulness.score,
                "Faithfulness_Reason": faithfulness.reason,
                "Answer_Relevancy": answer_relevancy.score,
                "Answer_Relevancy_Reason": answer_relevancy.reason,
                "Context_Relevancy": context_relevancy.score,
                "Context_Relevancy_Reason": context_relevancy.reason,
        }
    else:
        results = {
            "Faithfulness": faithfulness.score,
            "Faithfulness_Reason": faithfulness.reason,
            "Answer_Relevancy": answer_relevancy.score,
            "Answer_Relevancy_Reason": answer_relevancy.reason,
            "Context_Relevancy": context_relevancy.score,
            "Context_Relevancy_Reason": context_relevancy.reason,
            "Contextual_Recall": contextual_recall.score,
            "Contextual_Recall_Reason": contextual_recall.reason,
            "Legal_Correctness": legal_correctness.score,
            "Legal_Correctness_Reason": legal_correctness.reason
        }

    return results


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent
    PATH = BASE_DIR.parent / "results" / "csv" / "jogikerdesek.csv"

    limit = 250
    ind = 0

    if os.path.exists(PATH):
        df = pd.read_csv(PATH, dtype=object)
        #print(df.dtypes)

        for index, row in df.iterrows():
            if ind >= limit:
                break

            if not is_ground_truth:
                agent_output = row['Valasz']
                ground_truth = None
            else:
                agent_output = row['Valasz_Agent']
                ground_truth = row['Valasz']

            jelenlegi_achunk = row['A_chunk']
            faithfulness = row['Faithfulness']

            valasz_ures = pd.isna(agent_output) or str(agent_output).strip() == ""
            achunk_ures = pd.isna(jelenlegi_achunk) or str(jelenlegi_achunk).strip() == ""
            faithfulness_ures = pd.isna(faithfulness) or str(faithfulness).strip() == ""

            if valasz_ures and achunk_ures:
                print(f"Sor [{index}] még nincs megválaszolva, kihagyás.")
                continue

            if not faithfulness_ures:
                print(f"Sor [{index}] már ki van töltve, kihagyás.")
                continue

            input_q = row['Kerdes']

            retrieved_rag_chunks = [row["A_chunk"]]
            print("-" * 30)
            print(f"{index}: Kérdés feldolgozása: {input_q}")

            eredmenyek = evaluate_multi_agent_system(input_q,agent_output,retrieved_rag_chunks, ground_truth)

            for key in eredmenyek.keys():
                df.at[index, key] = eredmenyek[key]

            df.to_csv(PATH, index=False, encoding="utf-8-sig")
            #print(json.dumps(eredmenyek, indent=4, ensure_ascii=False))
            print("-" * 30)
            print("\n\n")


            ind+=1
    else:
        raise FileNotFoundError