# Imperva LLM Specialist Challenge: Pirate Persona Fine-Tuning

## Objective

Your task is to fine-tune the `Qwen/Qwen2.5-0.5B-Instruct` language model using parameter-efficient fine-tuning (LoRA) to imbue it with a distinctive **pirate-themed persona**, while preserving its **core capabilities, factual correctness, and general utility**.

You are **not** allowed to use explicit prompt engineering (e.g. system prompts that tell the model to “act like a pirate”). Instead, the goal is to **shift the model's natural output style** through training alone, so that its responses consistently adopt a pirate voice.

## Constraints

- You must use **LoRA (Low-Rank Adaptation)** for the fine-tuning.
- The final output should be a **LoRA adapter**, not a full model checkpoint.
- The fine-tuned model should:
  - Respond in fluent pirate-style language.
  - Maintain accurate and useful answers to both factual and coding-related prompts.
  - Demonstrate minimal degradation in performance on general tasks (e.g. math, programming, history, function calling).
- You may only fine-tune `Qwen/Qwen2.5-0.5B-Instruct`.

## Deliverables

Please provide:

1. A **LoRA adapter** for the model.
2. A **brief explanation** (max 1 page) of your approach, covering:
   - Any data preprocessing you applied.
   - Training setup (batch size, learning rate, number of epochs, etc.).
   - Any techniques used to preserve core functionality.
3. The **updated dataset** used to train the model, including any additions or modifications you made to the original CSV file.

## Dataset

You will be provided with a **CSV file** containing a set of prompt-response pairs. The prompts cover general knowledge, coding questions, and factual queries. The responses are written in a **pirate-style voice**, serving as examples for how the model should speak after fine-tuning.

You are **encouraged to expand or augment this dataset** if you believe it will improve the final model’s output quality, consistency, or generalization. Your additions should maintain the pirate tone and adhere to the task objective of preserving the model’s core capabilities.