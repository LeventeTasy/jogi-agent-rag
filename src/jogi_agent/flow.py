import json
import time
from crewai import Crew, Process
from crewai.flow import human_feedback
from crewai.flow.flow import Flow, listen, start, router, and_, or_
from dotenv import load_dotenv
from pathlib import Path
from .crew import JogiAgent, LegalResearchOutput
from jogi_agent.utils import get_config, initialize_firebase
import re
import uuid
import pandas as pd
from datetime import datetime


load_dotenv()

class JogiFlow(Flow):

    def __init__(self, /, testing=False, **data: any):
        super().__init__(**data)
        self.start_time = time.perf_counter()
        self.testing = testing

    @start()
    def init_flow(self):
        config = get_config()
        self.state["is_verbose"] = config["is_verbose"]
        self.state["deep_analysis"] = config["is_deep_analysis_enabled"]
        self.state["model"] = "base"

        self.state["correction_retries"] = 0
        self.state["verifier_counter"] = 0
        self.state["max_retries"] = 2

        self.state["total_tokens"] = 0
        self.state["prompt_tokens"] = 0
        self.state["completion_tokens"] = 0
        self.state["successful_requests"] = 0

        self.state["agent1_output"] = ""            # 1. agens
        self.state["rag_chunks"] = ""               # 2. agens
        self.state["cleaned_rag_chunks"] = ""       # 3. agens
        self.state["final_answer"] = ""  # 4/5. agens
        self.state["verifier_feedback"] = ""        # 5. agens


        if self.state["inputs"]["chatID"] == "":
            self.state["inputs"]["chatID"] = f"C_{uuid.uuid4()}".upper()
        self.state["question_id"] = f'{self.state["inputs"]["chatID"]}-{self.state["inputs"]["questionNumber"]}'

        if "inputs" not in self.state:
            self.state["inputs"] = {}

        if "history" not in self.state:
            self.state["history"] = []

        if "pdf_text" not in self.state:
            self.state["pdf_text"] = "None"

        if "init_tokens" not in self.state:
            self.state["init_tokens"] = 0
        else:
            self.state["total_tokens"] += self.state["init_tokens"].total_tokens
            self.state["prompt_tokens"] += self.state["init_tokens"].prompt_tokens
            self.state["completion_tokens"] += self.state["init_tokens"].completion_tokens
            self.state["successful_requests"] += self.state["init_tokens"].successful_requests

    def run_metrics(self, result):
        metrics = result.token_usage

        self.state["total_tokens"] += metrics.total_tokens
        self.state["prompt_tokens"] += metrics.prompt_tokens
        self.state["completion_tokens"] += metrics.completion_tokens
        self.state["successful_requests"] += metrics.successful_requests

    def get_question_id(self):
        return self.state["question_id"]

    def get_history(self):
        return self.state["history"]

    @listen(init_flow)
    def run_main_crew(self, *args):
        #print("Starting flow")
        #print(f"Flow State ID: {self.state['id']}")

        agent_instance = JogiAgent()
        tervezo_feladat = agent_instance.jogi_strategiai_tervezes_feladat()
        rag_task = agent_instance.jogi_kutatasi_feladat()
        megalapozottsag_task = agent_instance.jogszabalyi_megalapozottsag_feladat()
        advisor_task = agent_instance.jogi_tanacsadoi_feladat()
        verifier_task = agent_instance.jogszabalyi_ellenőzési_feladat()


        agent_instance.is_deep_analysis = False
        flow_inputs = self.state["inputs"]
        crew_result = agent_instance.crew().kickoff(inputs=flow_inputs)
        self.run_metrics(crew_result)

        self.state["agent1_output"] = tervezo_feladat.output.raw
        self.state["rag_chunks"] = rag_task.output.pydantic
        self.state["cleaned_rag_chunks"] = megalapozottsag_task.output.pydantic
        self.state["final_answer"] = advisor_task.output.raw
        self.state["verifier_feedback"] = verifier_task.output.raw
        self.state["verifier_counter"] += 1

    def get_chunks(self, pretty_print: bool = False):
        chunks: LegalResearchOutput = self.state["rag_chunks"]

        if not pretty_print:
            return chunks

        lines = []

        for question in chunks.sub_questions:
            for i, chunk in enumerate(question.results, start=1):
                lines.append(f"Törvény: {chunk.law}")
                # lines.append(f"Jogszabályhely: {chunk.article}")
                lines.append("")
                lines.append(chunk.raw_text.strip() if chunk.raw_text else "(Nincs szöveges tartalom)")
                lines.append("-" * 60)

        return "\n".join(lines)

    def get_verifier_counter(self):
        return self.state.get("verifier_counter")

    def get_chat_id(self):
        return self.state["inputs"]["chatID"]

    def get_metrics(self):
        return {"totalTokens": self.state["total_tokens"],
                "promptTokens": self.state["prompt_tokens"],
                "completionTokens": self.state["completion_tokens"],
                "successfulRequests": self.state["successful_requests"],
                'initTokens': self.state["init_tokens"],}

    @router(run_main_crew)
    def check_answer(self):

        if "HIBA ÉSZLELVE!" in self.state["verifier_feedback"]:
            return "javitas"
            #return "complete"
        elif "SIKER, ELLENŐZÉS BEFEJEZVE" in self.state["verifier_feedback"]:
            return "complete" # Ha a verifier jóváhagyja
        else:
            return "undecidable" # Ha a verifier agent rosszul címkézett

    @listen("javitas")
    def correction(self):
        print("Jogi Segéd újrafuttatása, korrekció folyamatban...")

        jogi_seged = JogiAgent()
        advisor_agent = jogi_seged.jogi_advisor()
        advisor_task = jogi_seged.jogi_tanacsadoi_feladat()

        correction_agent = jogi_seged.jogi_fact_checker()
        correction_task = jogi_seged.jogszabalyi_ellenőzési_feladat()

        # Frissitjuk az advisor promptot dinamikusan
        advisor_task.description = f"""
        KÖTELEZŐ JAVÍTÁSI FELADAT! A korábbi jogi válaszod elbukott az ellenőrzésen.
        
        Itt van a KORÁBBI (HIBÁS) VÁLASZOD, amit ki kell javítanod:
        {self.state['final_answer']}
        
        AZ ELLENŐRZŐ ÁGENS JELENTÉSE (Ezeket a hibákat kell kijavítanod a fenti szövegben):
        {self.state['verifier_feedback']}
        
        A HITELES RAG FORRÁSSZÖVEGEK (Csak és kizárólag ezekre támaszkodhatsz):
        {self.state['rag_chunks']}
        
        FONTOS: Ne találj ki új törvényeket, ne csonkíts idézeteket! 
        Módosítsd a korábbi válaszodat a jelentés alapján, és generáld le a tökéletesen javított, végleges verziót!
        """

        if "RAG FORRÁS:" not in correction_task.description:
            correction_task.description += f""" 
                RAG FORRÁS:
                {self.state['rag_chunks']}
                                            """

        if self.state["correction_retries"] < self.state["max_retries"]:

            self.state["correction_retries"] += 1
            mini_crew = Crew(
                agents=[advisor_agent, correction_agent],
                tasks=[advisor_task, correction_task],
                process=Process.sequential,
                verbose=self.state["is_verbose"]
            )


            while self.state["correction_retries"] < self.state["max_retries"]:

                mini_crew_result = mini_crew.kickoff()
                self.run_metrics(mini_crew_result)

                self.state["final_answer"] = mini_crew_result.tasks_output[0].raw
                self.state["verifier_feedback"] = mini_crew_result.tasks_output[1].raw
                self.state["verifier_counter"] += 1

                if "SIKER, ELLENŐRZÉS BEFEJEZVE" in self.state["verifier_feedback"]:
                    print("A korrekció sikeres.")
                    return

                self.state["correction_retries"] += 1

        else:
            # Megjegyzés: Memory-ra későbbiekben lehet szükség lesz
            mini_crew = Crew(
                agents=[advisor_agent],
                tasks=[advisor_task],
                process=Process.sequential,
                verbose=self.state["is_verbose"]
            )

            self.state["final_answer"] = mini_crew.kickoff().raw

            self.run_metrics(self.state["final_answer"])

    @listen("undecidable")
    def warning_undecidable(self):
        print("Hiba: Verifier agent - Rossz címkézés")
        return "Hiba: Verifier agent - Rossz címkézés\n" + self.state["final_answer"]

    def save_log(self):
        BASE_DIR = Path(__file__).resolve().parent.parent.parent
        PATH = BASE_DIR / "logs" / "log.xlsx"

        log = pd.read_excel(PATH)

        log.loc[len(log)] = {
            "QuestionID": self.state["question_id"],
            "UserID": "U_1",
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Question": self.state["inputs"]["topic"],
            "Chunks": self.get_chunks(pretty_print=True),
            "Answer": self.state["final_answer"],
            "Runtime": time.perf_counter() - self.start_time,
            "Total_Tokens": self.state["total_tokens"],
            "Prompt_Tokens": self.state["prompt_tokens"],
            "Completion_Tokens": self.state["completion_tokens"],
            "Successful_Requests": self.state["successful_requests"],
            "Read_PDF": self.state["pdf_text"],
            "Agent1_Output": self.state["agent1_output"],
            "Agent2_Output": self.state["rag_chunks"].model_dump(mode="json"),
            "Agent3_Output": self.state["cleaned_rag_chunks"].model_dump(mode="json"),
            "Agent5_Output": self.state["verifier_feedback"],
            "Verifier_Agent_Runs": self.state["verifier_counter"],
            "DeepAnalysis_Questions": self.state["inputs"]["da_questions"],
            "DeepAnalysis_Answers": self.state["inputs"]["da_answers"],
            "Model": self.state["model"]
        }

        log.to_excel(PATH, index=False)

    def save_log_fb(self):
        db = initialize_firebase()

        chat_id = self.state["inputs"]["chatID"]
        question_id = self.state["question_id"]
        topic = self.state["inputs"]["topic"]
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conv_ref = db.collection("conversations").document(chat_id)
        conv_doc = conv_ref.get()

        # 1. Ha a beszélgetés még nem létezik az adatbázisban -> EZ AZ ELSŐ KÉRDÉS!
        if not conv_doc.exists:
            # Levágjuk 50 karakternél, hogy tiszta címsor legyen
            conv_title = (topic[:50] + "...") if len(topic) > 50 else topic

            conv_ref.set(
                {
                    "ChatID": chat_id,
                    "UserID": self.state["inputs"]["username"],
                    "ConversationName": conv_title,
                    "CreatedAt": now_str,
                    "LastUpdated": now_str,
                    "LastQuestion": topic,
                }
            )
        else:
            # 2. Ha már létezik a beszélgetés -> KÉSŐBBI KÉRDÉS: a ConversationName-et nem bántjuk!
            conv_ref.update({"LastUpdated": now_str, "LastQuestion": topic})

        # 3. Kérdés mentése a 'messages' alkollekcióba
        conv_ref.collection("messages").document(question_id).set(
            {
                "QuestionID": question_id,
                "ChatID": chat_id,
                "UserID": self.state["inputs"]["username"],
                "Timestamp": now_str,
                "Question": topic,
                "Chunks": self.get_chunks(pretty_print=True),
                "Answer": self.state["final_answer"],
                "Runtime": time.perf_counter() - self.start_time,
                "Total_Tokens": self.state["total_tokens"],
                "Prompt_Tokens": self.state["prompt_tokens"],
                "Completion_Tokens": self.state["completion_tokens"],
                "Successful_Requests": self.state["successful_requests"],
                "Read_PDF": self.state["pdf_text"],
                "Agent1_Output": self.state["agent1_output"],
                "Agent2_Output": self.state["rag_chunks"].model_dump(mode="json"),
                "Agent3_Output": self.state["cleaned_rag_chunks"].model_dump(mode="json"),
                "Agent5_Output": self.state["verifier_feedback"],
                "Verifier_Agent_Runs": self.state["verifier_counter"],
                "DeepAnalysis_Questions": self.state["inputs"]["da_questions"],
                "DeepAnalysis_Answers": self.state["inputs"]["da_answers"],
                "Model": self.state["model"]
            }
        )


    @listen(or_(correction, "complete", warning_undecidable))
    def finish_flow(self):

        if not isinstance(self.state.get("history"), list):
            self.state["history"] = []

        if self.state["inputs"]["details"] == "":
            self.state["history"].append({"role": "Felhasználó", "content": self.state["inputs"]["topic"]})
        else:
            self.state["history"].append({"role": "Felhasználó", "content": self.state["inputs"]["topic"] + f"\n###Felhasználó kiegészítése: {self.state['inputs']['details']}"})
        self.state["history"].append({"role": "Asszisztens", "content": self.state["final_answer"]})

        # print("Felhasznált chunkok:\n" + self.get_chunks(pretty_print=True))

        try:
            self.save_log_fb()
            self.save_log()
        except FileNotFoundError:
            print("Hiba: Log nem lett mentve!")
            pass

        if self.testing:
            return self.state["final_answer"] + f"\nVerifier futttatva: {self.state['verifier_counter']}" + f"\n RAG CHUNKS: {self.state['rag_chunks']}"

        else:
            return self.state["final_answer"]

