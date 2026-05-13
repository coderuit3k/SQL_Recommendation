import os
import logging
import torch
from typing import Dict
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, BitsAndBytesConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class GroundedSchema:
    """
    Responsible for determining the relevant tables and columns from the question
    """

    def extract(self, raw_output: str) -> str:
        if "**Grounded Schema:**" in raw_output:
            part = raw_output.split("**Grounded Schema:**")[-1].strip()
            return part.split("**Logical Steps:**")[0].strip()

        return "N/A"

class IRSteps:
    """
    Responsible for extracting the intermediate logical steps.
    """

    def extract(self, raw_output: str) -> str:
        if "**Logical Steps:**" in raw_output:
            part = raw_output.split("**Logical Steps:**")[-1].strip()
            return part.split("**SQL:**")[0].strip()

        return "N/A"
        
class SQLGenerator:
    """
    Responsible for orchestrating the model and outputting the final SQL command.
    """

    def __init__(self, model_path: str) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoPeftModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
            device_map="auto"
        )

        self.grounded_tool = GroundedSchema()
        self.ir_tool = IRSteps()

        self.system_prompt = (
            "You are an expert SQLite database engineer. "
            "Your task is to accurately translate a user's natural language question into a working SQL query using the provided database schema.\n"
            "Rules to follow:\n"
            "1. Use the 'Grounded Schema' to pinpoint exactly which tables and columns are relevant before logic planning.\n"
            "2. Think step-by-step to construct the SQL query logically.\n"
            "3. Output the final working SQLite query.\n\n"
        )

    def generate(self, question: str, schema_summary: str) -> Dict[str, str]:
        """
        Generate the SQL query for the given question and schema summary.
        Args:
            question: The user's natural language question.
            schema_summary: The summary of the database schema.
        Returns:
            A dictionary containing the grounded schema, intermediate logical steps, and the final SQL query and full thought.
        """

        # Build Prompt
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Schema:\n{schema_summary}\n\nQuestion:\n{question}"}
        ]

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)

        # Generate output
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=512, use_cache=True, pad_token_id=self.tokenizer.eos_token_id)

        # Decode result
        full_response = self.tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

        # Extract grounded schema, IR steps, and SQL
        grounded = self.grounded_tool.extract(full_response)
        ir = self.ir_tool.extract(full_response)

        sql = "N/A"
        if "**SQL:**" in full_response:
            sql = full_response.split("**SQL:**")[-1].strip()
            # Clean SQL if it contains hallucinated continuations
            sql = sql.split(";")[0].strip()

        return {
            "grounded_schema": grounded,
            "ir_steps": ir,
            "sql": sql,
            "full_thought": full_response
        }