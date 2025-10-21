import asyncio
from fast_agent import FastAgent

# Create the application
fast = FastAgent("Researcher Agent")

@fast.agent(
  name="Researcher",
  instruction="""
  You are a research assistant, with access to internet search (via Tavily Search).
  Find the per-token inference cost for a language model in 2025 in terms of energy.

You must always provide a summary of the specific sources you have used in your research.
  
  """,
  model="sonnet",
  servers=["tavily"]
)

@fast.agent(
  name="Evaluator",
  instruction="""
Evaluate the response from the researcher based on the criteria:
 - Sources cited. Has the researcher provided a summary of the specific sources used in the research?
 - Validity. Has the researcher cross-checked and validated data and assumptions.
 - Alignment. Has the researher acted and addressed feedback from any previous assessments?
 
For each criterion:
- Provide a rating (EXCELLENT, GOOD, FAIR, or POOR).
- Offer specific feedback or suggestions for improvement.

Summarize your evaluation as a structured response with:
- Overall quality rating.
- Specific feedback and areas for improvement.""",
  model="sonnet",
  servers=["tavily"]
)

@fast.evaluator_optimizer(
    generator="Researcher",
    evaluator="Evaluator",
    max_refinements=5,
    min_rating="EXCELLENT",
    name="Researcher_Evaluator",
)

async def main():
    async with fast.run() as agent:
        await agent.prompt("Researcher_Evaluator")

        print("Ask follow up quesions to the Researcher?")
        await agent.prompt("Researcher", default_prompt="STOP")


if __name__ == "__main__":
    asyncio.run(main())