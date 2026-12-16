from typing import List, Literal

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from dotenv import load_dotenv
from jogi_agent.utils import get_config
from jogi_agent.tools.RAGTool import RagTool
from pydantic import BaseModel, Field, model_validator

import os
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

load_dotenv()


class RagChunk(BaseModel):
    """Egyetlen nyers találat a jogi vektoradatbázisból."""

    chunk_id: str = Field(description="A vektoradatbázis által visszaadott chunk azonosítója")
    source: str = Field(description="A forrásfájl neve")
    law: str = Field(description="A törvény pontos megnevezése")
    page: int | str = Field(description="A forrásdokumentumban szereplő oldalszám")
    article: str = Field(description="A jogszabályi szakasz vagy cikk azonosítója")
    raw_text: str = Field(description="A teljes, változtatás nélkül kinyert szövegblokk")
    distance: float = Field(description="A vektoros keresés által visszaadott távolságérték")

class ResearchSubquestion(BaseModel):
    """Egy rész-kérdéshez tartozó kutatási eredmények."""

    sub_question_index: int = Field(description="A rész-kérdés sorszáma")
    sub_question: str = Field(description="A Jogi Stratéga által megadott rész-kérdés")
    results: List[RagChunk] = Field(min_length=1, description="A rész-kérdéshez tartozó külön keresési találatok")


class LegalResearchOutput(BaseModel):
    """A teljes jogi kutatás strukturált kimenete."""

    sub_questions: List[ResearchSubquestion] = Field(
        min_length=1,
        description="A rész-kérdések és az azokhoz tartozó kutatási eredmények")

class GroundingSelection(BaseModel):
    """A verifier által kiválasztott jogszabályi bizonyíték."""

    chunk_id: str = Field(
        description="Az eredeti kutatási találat chunk azonosítója")

    quote: List[str] = Field(
        min_length=1,
        description="A forrásszövegből kiválasztott releváns jogszabályi mondatok")

    article: str = Field(description="A pontosított jogszabályi hivatkozás, bekezdéssel és alponttal")


class GroundedSubquestion(BaseModel):
    """Egy rész-kérdés jogszabályi megalapozottsága."""

    sub_question_index: int
    sub_question: str

    status: Literal[
        "grounded",
        "partially_grounded",
        "insufficient_evidence"
    ] = Field(
        description="A rész-kérdés jogszabályi alátámasztottsága")

    results: List[GroundingSelection] = Field(
        default_factory=list,
        description="A A kiválasztott és validálandó jogszabályi találatok")

class LegalGroundingOutput(BaseModel):
    """A jogszabályi grounding teljes strukturált kimenete."""

    results: List[GroundedSubquestion] = Field(
        min_length=1,
        description="A validált eredmények rész-kérdésenként csoportosítva")

class GroundedRagOutput(RagChunk):
    """A végleges, jogilag validált forrástalálat."""

    quote: List[str] = Field(
        min_length=1,
        description="A raw_text mezőből szó szerint, karakterpontosan kiválasztott releváns jogszabályi mondatok")

@CrewBase
class JogiAgent():
    """JogiAgent crew"""

    api_key = os.getenv("GOOGLE_API_KEY")
    llm_model = str(os.getenv("MODEL"))

    config = get_config()

    is_verbose = config["is_verbose"]
    is_deep_analysis = config["is_deep_analysis_enabled"]

    agents: list[BaseAgent]
    tasks: list[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools



    @agent
    def jogi_strategist(self) -> Agent:
        return Agent(
            config=self.agents_config['jogi_strategist'],  # type: ignore[index]
            verbose=self.is_verbose,
            temperature=0.1,
            max_retries=5
        )

    @agent
    def jogi_researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['jogi_researcher'], # type: ignore[index]
            verbose=self.is_verbose,
            temperature=0.1,
            max_retries=5,
            max_iter=5
        )

    @agent
    def jogi_grounding_verifier(self) -> Agent:
        return Agent(
            config=self.agents_config['jogi_grounding_verifier'],  # type: ignore[index]
            verbose=self.is_verbose,
            temperature=0.1,
            max_retries=5
        )

    @agent
    def jogi_advisor(self) -> Agent:
        return Agent(
            config=self.agents_config['jogi_advisor'], # type: ignore[index]
            verbose=self.is_verbose,
            temperature = 0.1,
            max_retries=5
        )

    @agent
    def jogi_fact_checker(self) -> Agent:
        return Agent(
            config=self.agents_config['jogi_fact_checker'],  # type: ignore[index]
            verbose=self.is_verbose,
            temperature=0.1,
            max_retries=5
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task


    @task
    def jogi_strategiai_tervezes_feladat(self) -> Task:
        return Task(
            config=self.tasks_config['jogi_strategiai_tervezes_feladat'], # type: ignore[index]
        )

    @task
    def jogi_kutatasi_feladat(self) -> Task:
        return Task(
            config=self.tasks_config['jogi_kutatasi_feladat'],  # type: ignore[index]
            tools=[RagTool()],
            output_pydantic=LegalResearchOutput
        )

    @task
    def jogszabalyi_megalapozottsag_feladat(self) -> Task:
        return Task(
            config=self.tasks_config['jogszabalyi_megalapozottsag_feladat'], # type: ignore[index]
            output_file='report.md',
            output_pydantic=GroundingSelection
        )

    @task
    def jogi_tanacsadoi_feladat(self) -> Task:
        return Task(
            config=self.tasks_config['jogi_tanacsadoi_feladat'], # type: ignore[index]
            output_file='report.md'
        )

    @task
    def jogszabalyi_ellenőzési_feladat(self) -> Task:
        return Task(
            config=self.tasks_config['jogszabalyi_ellenőzési_feladat']  # type: ignore[index]
        )

    @crew
    def crew(self) -> Crew:
        """Creates the JogiAgent crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=self.is_verbose
        )
