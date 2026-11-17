import torch


def extract_activations(texts, model, tokenizer, layer_idx=18):
    """
    Extracts the activations from a specified layer of a transformer model for a list of 
    input texts.
    
    Args:
        texts (list of str): The input texts for which to extract activations.
        model (torch.nn.Module): The transformer model from which to extract activations.
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer corresponding to the 
        model.
        layer_idx (int): The index of the layer from which to extract activations. 
        Default is 18.
        
    Returns:
        torch.Tensor: A tensor containing the extracted activations with shape 
        (batch_size, hidden_size), where batch_size is the number of input texts and 
        hidden_size is the size of the hidden layer.
    """

    model_device = next(model.parameters()).device
    if tokenizer.padding_side != "right":
        raise ValueError(
            "Tokenizer must be set to right padding side for this function to work " \
            "correctly."
        )
    texts_tokens = tokenizer(texts, padding=True, return_tensors='pt').to(model_device)
    with torch.no_grad():
        outputs = model(**texts_tokens, output_hidden_states=True)
    layer_idx_activations = outputs.hidden_states[layer_idx]
    meaningful_indices = texts_tokens['attention_mask'].sum(dim=1) - 1
    batch_indices = torch.arange(texts_tokens['input_ids'].shape[0],
                                 device = layer_idx_activations.device)
    token_activations = layer_idx_activations[batch_indices, meaningful_indices, :]
    return token_activations