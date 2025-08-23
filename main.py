from transformers import GPT2LMHeadModel, GPT2Tokenizer

def generate_text(prompt: str, max_length: int = 100):
    # Load GPT-2
    model_name = "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    # Encode prompt
    inputs = tokenizer.encode(prompt, return_tensors="pt")

    # Generate text
    outputs = model.generate(
        inputs,
        max_length=max_length,
        num_return_sequences=1,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )

    # Decode output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text


if __name__ == "__main__":
    print("=== GPT-2 Text Generator ===")
    user_prompt = input("Enter a prompt: ")
    result = generate_text(user_prompt)
    print("\n--- Generated Text ---\n")
    print(result)￼Enter
