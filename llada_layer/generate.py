# Copyright 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# Modified from LLaDA repos: https://github.com/ML-GSAI/LLaDA

import torch
import numpy as np
import torch.nn.functional as F
import os
from transformers import AutoTokenizer, AutoModel
from model.modeling_llada import LLaDAModelLM

from torch.cuda import nvtx


def add_gumbel_noise(logits, temperature):
    """
    Gumbel-max sampling from categorical distribution.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves
    perplexity but reduces generation quality. Therefore float64 is used.
    """
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(block_mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """
    block_mask_index: (B, L) bool – which positions are masked in the current block
    returns: (B, steps) int – how many tokens to transfer at each step per batch item
    """
    device = block_mask_index.device
    dtype = torch.long

    total = block_mask_index.sum(dim=1)                  # (B,)
    base  = torch.div(total, steps, rounding_mode='floor')  # (B,)
    rem   = total - base * steps                         # (B,)

    # Start with base for all steps
    num_transfer_tokens = base.unsqueeze(1).expand(-1, steps).to(dtype)  # (B, steps)

    # Add +1 to the first `rem[b]` steps for each batch b — without tensor slicing
    cols = torch.arange(steps, device=device).unsqueeze(0)               # (1, steps)
    add_mask = cols < rem.unsqueeze(1)                                   # (B, steps)
    num_transfer_tokens = num_transfer_tokens + add_mask.to(dtype)       # (B, steps)

    return num_transfer_tokens


# =============================================================================
# Placeholder: Original LLaDA generate function (not used in current experiment)
# =============================================================================

@torch.no_grad()
def generate(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking="low_confidence", mask_id=126336, threshold=None, factor=None
):
    """
    Placeholder: Basic generate without cache optimization.
    Current experiment uses layer_skip mode and does not call this function.
    For implementation, refer to the original LLaDA repository.
    """
    raise NotImplementedError(
        "generate() is not implemented. Please use use_cache=True mode for current experiment. "
        "For basic version, see https://github.com/ML-GSAI/LLaDA"
    )


@torch.no_grad()
def generate_with_prefix_cache(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking="low_confidence", mask_id=126336, threshold=None, factor=None
):
    """
    Placeholder: Generate with prefix cache.
    Current experiment uses layer_skip mode and does not call this function.
    For implementation, refer to the original LLaDA repository.
    """
    raise NotImplementedError(
        "generate_with_prefix_cache() is not implemented. "
        "Please use layer_skip=True or dual_cache=True mode for current experiment. "
        "For this version, see https://github.com/ML-GSAI/LLaDA"
    )


@torch.no_grad()
def generate_with_dual_cache(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking="low_confidence", mask_id=126336, threshold=None, factor=None
):
    B = prompt.shape[0]
    Lp = int(prompt.shape[1])  # Python int, not Tensor
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    # x: (B, Lp + gen_length)
    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :Lp] = prompt

    nfe = 0

    for nb in range(num_blocks):
        s = Lp + nb * block_length
        e = s + block_length

        # Masks/indices for the current block
        block_mask_index = (x[:, s:e] == mask_id)  # (B, block_length)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)  # (B, steps_per_block)

        # 1) Warm KV-cache on the full prefix once per block
        out_full = model(x, use_cache=True)
        past_key_values = out_full.past_key_values
        nfe += 1

        # Build a replace_position tensor indicating the block range (static slice)
        replace_position = torch.zeros_like(x, dtype=torch.bool)
        replace_position[:, s:e] = True  # boolean mask (not a dynamic slice bound)

        # Step 0: do an initial transfer on the full logits
        global_mask_index = (x == mask_id)
        # Do not touch beyond current block in this phase
        global_mask_index[:, e:] = False

        if factor is None:
            quota0 = None if threshold is not None else num_transfer_tokens[:, 0]  # (B,)
            x0, transfer_index = get_transfer_index(
                out_full.logits, temperature, remasking, global_mask_index, x, quota0, threshold
            )
        else:
            x0, transfer_index = get_transfer_index_dynamic(
                out_full.logits, temperature, remasking, global_mask_index, x, None, factor
            )

        # In-place update via torch.where (no tensor-slice assignment with mask)
        x = torch.where(transfer_index, x0, x)

        # 2) Semi-autoregressive refinement, fixed number of steps (graph-friendly)
        #    Each iteration runs on the current block with KV-cache and replace_position
        for i in range(1, steps_per_block):
            # Evaluate logits only for current block with cache
            if (x[:, s:e] == mask_id).sum() == 0:
                break
            logits_blk = model(
                x[:, s:e], past_key_values=past_key_values, use_cache=True, replace_position=replace_position
            ).logits  # shape expected by get_transfer_index*

            # Mask and quota for this step (all tensor ops)
            mask_blk = (x[:, s:e] == mask_id)  # (B, block_length)

            if factor is None:
                quota_i = None if threshold is not None else num_transfer_tokens[:, i]  # (B,)
                x0_blk, transfer_idx_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], quota_i, threshold
                )
            else:
                x0_blk, transfer_idx_blk = get_transfer_index_dynamic(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], None, factor
                )

            # Merge back into x[:, s:e] using torch.where (no masked slice assignment)
            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_idx_blk, x0_blk, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)  # static concatenation

            nfe += 1

    return x, nfe



def get_transfer_index(
    logits: torch.Tensor,
    temperature: float,
    remasking: str,
    mask_index: torch.Tensor,   # (B, L) bool
    x: torch.Tensor,            # (B, L) long
    num_transfer_tokens,        # (B,) or (B,1) long tensor, or None when threshold is used
    threshold: float = None,
):
    """
    Returns:
        x0: (B, L) long — proposed tokens
        transfer_index: (B, L) bool — which positions to update this step
    """
    # 1) Sample proposal x0
    # Gumbel-noise for exploration; if temperature==0, add_gumbel_noise should no-op
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)  # (B, L), long

    # 2) Confidence for chosen tokens (or random)
    if remasking == "low_confidence":
        # Use higher precision for softmax stability
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)  # (B, L), float64
    elif remasking == "random":
        x0_p = torch.rand(x0.shape, device=x0.device, dtype=torch.float64)  # (B, L)
    else:
        raise NotImplementedError(remasking)

    # Only modify masked spots; keep others as original x and set their confidence to -inf
    x0 = torch.where(mask_index, x0, x)

    neg_inf = torch.tensor(torch.finfo(x0_p.dtype).min, device=x0_p.device, dtype=x0_p.dtype)
    confidence = torch.where(mask_index, x0_p, neg_inf)  # (B, L)

    # 3) Pick positions to transfer (vectorized)
    if threshold is not None:
        # Transfer all masked positions whose confidence >= threshold
        # (No top-k; purely threshold-based)
        transfer_index = mask_index & (confidence >= threshold)

        # at least one token is transferred "always unmask max c^i"
        max_conf_indices = torch.argmax(confidence, dim=1, keepdim=True) # (B, 1)
        force_mask = torch.zeros_like(transfer_index).scatter_(1, max_conf_indices, True)

        # (Above Threshold) OR (Is Max Confidence)
        transfer_index = transfer_index | force_mask

        # Safety: do not unmask something that was not masked (consider fully unmasked rows)
        transfer_index = transfer_index & mask_index

        return x0, transfer_index

    # Else: per-row top-k with varying k (num_transfer_tokens), fully batched
    if num_transfer_tokens is None:
        raise ValueError("num_transfer_tokens must be a tensor when threshold is None.")

    # Ensure shape (B,) long
    if num_transfer_tokens.dim() == 2 and num_transfer_tokens.size(1) == 1:
        num_transfer_tokens = num_transfer_tokens.squeeze(1)
    num_transfer_tokens = num_transfer_tokens.to(dtype=torch.long, device=confidence.device)
    num_transfer_tokens = torch.clamp(num_transfer_tokens, min=0)

    # Sort confidences descending (masked positions are valid; others are -inf)
    # idx: (B, L) gives positions in original sequence sorted by confidence
    values, idx = torch.sort(confidence, dim=1, descending=True)

    B, L = confidence.shape
    # Build a mask that is True for the first k[b] columns in each row (sorted order)
    cols = torch.arange(L, device=confidence.device).unsqueeze(0).expand(B, L)   # (B, L)
    k_expanded = num_transfer_tokens.unsqueeze(1).expand(B, L)                   # (B, L)
    select_sorted = cols < k_expanded                                            # (B, L) bool

    # Scatter the sorted True/False back to original column order
    # Use integer scatter then cast to bool (scatter_ on bool can be finicky across versions)
    transfer_int = torch.zeros(B, L, device=confidence.device, dtype=torch.int8) # (B, L)
    transfer_int = transfer_int.scatter(1, idx, select_sorted.to(torch.int8))
    transfer_index = transfer_int.bool() & mask_index  # ensure we never select unmasked

    return x0, transfer_index

def get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, num_transfer_tokens, factor=1):
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1) # b, l
    if remasking == 'low_confidence':
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.squeeze(
            torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
    elif remasking == 'random':
        x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
    else:
        raise NotImplementedError(remasking)
    
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    
    for j in range(confidence.shape[0]):
        num_tokens = int(num_transfer_tokens[j].item())
        if num_tokens == 0:
            continue
        
        ns=list(range(1,num_transfer_tokens[j]+1))
        es=[factor/(n+1) for n in ns]
        threshs=[1-e for e in es]

        # at least one token is transferred
        threshs[0]=-1
        sorted_confidence=torch.sort(confidence[j][mask_index[j]],dim=-1,descending=True)[0]
        assert len(sorted_confidence)==len(threshs)
        for top_i in range(len(threshs)):
            if sorted_confidence[top_i]<threshs[top_i]:
                break

        if top_i == 0 or top_i == len(threshs)-1:
            top_i+=1

        _, select_index = torch.topk(confidence[j], k=top_i)
        transfer_index[j, select_index] = True

    return x0, transfer_index

# =============================================================================
# Layer-Level Skip: Based on dual_cache, actually skip layer computation
# =============================================================================

@torch.no_grad()
def generate_with_layer_skip(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking="low_confidence", mask_id=126336, threshold=None, factor=None,
    layer_skip_threshold=0.99,
):
    """
    Layer skip version based on dual_cache.
    
    Layer Skip Logic:
    - If previous layer's input-output similarity > layer_skip_threshold, skip current layer
    - When skipping, output = input (identity mapping)
    - Layers skipped in previous step must be recomputed in current step
    
    Args:
        layer_skip_threshold: Similarity threshold to trigger skip (default: 0.99)
                              Set to 1.0 to degrade to normal dual_cache version
    
    Returns:
        (x, nfe, skip_stats): Generated result, number of forward passes, skip statistics
    """
    B = prompt.shape[0]
    Lp = int(prompt.shape[1])
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :Lp] = prompt

    n_layers = model.model.config.n_layers
    
    # Layer skip state
    last_step_io_sim = {}      # Previous step's input-output similarity for each layer
    last_step_skipped = set()  # Layers skipped in previous step
    
    # Statistics
    total_layers_computed = 0
    total_layers_skipped = 0

    nfe = 0

    for nb in range(num_blocks):
        s = Lp + nb * block_length
        e = s + block_length

        block_mask_index = (x[:, s:e] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        # Reset state at the start of each block
        last_step_io_sim.clear()
        last_step_skipped.clear()

        # 1) Warm KV-cache (first forward, no layer skipping, collect similarity)
        out_full = model(x, use_cache=True, output_hidden_states=True)
        past_key_values = out_full.past_key_values
        hidden_states = out_full.hidden_states  # tuple of (n_layers+1) tensors
        nfe += 1
        
        # Compute input-output similarity for each layer (for next step decision)
        # hidden_states[i] is layer i's input, hidden_states[i+1] is layer i's output
        for layer_idx in range(n_layers):
            inp = hidden_states[layer_idx]
            out = hidden_states[layer_idx + 1]
            # Compute cosine similarity
            flat_inp = inp.reshape(-1).float()
            flat_out = out.reshape(-1).float()
            sim = F.cosine_similarity(flat_inp.unsqueeze(0), flat_out.unsqueeze(0)).item()
            last_step_io_sim[layer_idx] = sim
        
        total_layers_computed += n_layers

        replace_position = torch.zeros_like(x, dtype=torch.bool)
        replace_position[:, s:e] = True

        global_mask_index = (x == mask_id)
        global_mask_index[:, e:] = False

        if factor is None:
            quota0 = None if threshold is not None else num_transfer_tokens[:, 0]
            x0, transfer_index = get_transfer_index(
                out_full.logits, temperature, remasking, global_mask_index, x, quota0, threshold
            )
        else:
            x0, transfer_index = get_transfer_index_dynamic(
                out_full.logits, temperature, remasking, global_mask_index, x, None, factor
            )

        x = torch.where(transfer_index, x0, x)

        # 2) Semi-autoregressive refinement with layer skip
        for i in range(1, steps_per_block):
            if (x[:, s:e] == mask_id).sum() == 0:
                break
            
            # Decide which layers to skip based on previous step's similarity
            # layer 0 not skipped (first layer), last 8 layers not skipped (ensure output quality)
            skip_layers = set()
            for layer_idx in range(1, n_layers - 8):  # layer 1 to n_layers-9
                prev_layer = layer_idx - 1
                # Condition: previous layer similarity is high AND current layer was not skipped last step
                if (prev_layer in last_step_io_sim and 
                    last_step_io_sim[prev_layer] > layer_skip_threshold and
                    layer_idx not in last_step_skipped):
                    skip_layers.add(layer_idx)
            
            # Forward with skip_layers
            out_blk = model(
                x[:, s:e], 
                past_key_values=past_key_values, 
                use_cache=True, 
                replace_position=replace_position,
                output_hidden_states=True,
                skip_layers=skip_layers,
            )
            logits_blk = out_blk.logits
            hidden_states = out_blk.hidden_states
            
            # Update statistics
            total_layers_computed += (n_layers - len(skip_layers))
            total_layers_skipped += len(skip_layers)
            
            # Update last_step state
            last_step_skipped = skip_layers.copy()
            last_step_io_sim.clear()
            for layer_idx in range(n_layers):
                if layer_idx not in skip_layers:
                    inp = hidden_states[layer_idx]
                    out = hidden_states[layer_idx + 1]
                    flat_inp = inp.reshape(-1).float()
                    flat_out = out.reshape(-1).float()
                    sim = F.cosine_similarity(flat_inp.unsqueeze(0), flat_out.unsqueeze(0)).item()
                    last_step_io_sim[layer_idx] = sim

            mask_blk = (x[:, s:e] == mask_id)

            if factor is None:
                quota_i = None if threshold is not None else num_transfer_tokens[:, i]
                x0_blk, transfer_idx_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], quota_i, threshold
                )
            else:
                x0_blk, transfer_idx_blk = get_transfer_index_dynamic(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], None, factor
                )

            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_idx_blk, x0_blk, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)

            nfe += 1

    total = total_layers_computed + total_layers_skipped
    skip_stats = {
        'total_layers_computed': total_layers_computed,
        'total_layers_skipped': total_layers_skipped,
        'skip_rate': total_layers_skipped / total if total > 0 else 0,
    }

    return x, nfe, skip_stats


def main():
    device = 'cuda'

    # model = LLaDAModelLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    # tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)

    model = LLaDAModelLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)
    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    m = [{"role": "user", "content": prompt}, ]
    prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)

    input_ids = tokenizer(prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    with torch.inference_mode():
        nvtx.range_push("INFER")

        out = generate_with_dual_cache(model, input_ids, steps=128, gen_length=128, block_length=32, temperature=0., remasking='low_confidence')
    
        torch.cuda.synchronize()
        nvtx.range_pop()
    print(tokenizer.batch_decode(out[0][:, input_ids.shape[1]:], skip_special_tokens=True)[0])

# =============================================================================
# Layer-Level Analysis: Hook-based generation for studying inter-layer similarity
# =============================================================================

class LayerHiddenStatesCollector:
    """
    Collect input and output hidden states for each Transformer Block.
    
    Purpose: Analyze cosine similarity between adjacent layers to inform layer-level skip strategy.
    
    Hook mechanism:
    - Register hooks before and after forward pass of each LLaDALlamaBlock
    - Collect input x and output (output, cache) where output is the hidden states
    """
    
    def __init__(self):
        self.layer_inputs = {}   # {layer_idx: tensor}
        self.layer_outputs = {}  # {layer_idx: tensor}
        self.handles = []
        self._enabled = True
    
    def clear(self):
        """Clear collected data while keeping hooks"""
        self.layer_inputs.clear()
        self.layer_outputs.clear()
    
    def enable(self):
        self._enabled = True
    
    def disable(self):
        self._enabled = False
    
    def _make_pre_hook(self, layer_idx):
        """Create forward pre-hook to collect layer input"""
        def hook(module, args):
            if not self._enabled:
                return
            # args[0] is x (hidden states input)
            x = args[0]
            # Save detached clone to avoid affecting computation graph
            self.layer_inputs[layer_idx] = x.detach().clone()
        return hook
    
    def _make_post_hook(self, layer_idx):
        """Create forward hook to collect layer output"""
        def hook(module, args, output):
            if not self._enabled:
                return
            # output is (hidden_states, cache)
            hidden_states = output[0]
            self.layer_outputs[layer_idx] = hidden_states.detach().clone()
        return hook
    
    def register_hooks(self, model):
        """
        Register hooks on all Transformer Blocks in the model.
        
        Args:
            model: LLaDAModelLM instance
        """
        self.remove_hooks()  # Remove old hooks first
        
        # Get transformer blocks
        llada_model = model.model  # LLaDAModel
        if hasattr(llada_model.transformer, 'blocks'):
            blocks = llada_model.transformer.blocks
        else:
            # If using block_groups, need to expand
            blocks = []
            for group in llada_model.transformer.block_groups:
                blocks.extend(list(group))
        
        for layer_idx, block in enumerate(blocks):
            # Register pre-forward hook (collect input)
            handle_pre = block.register_forward_pre_hook(self._make_pre_hook(layer_idx))
            self.handles.append(handle_pre)
            
            # Register forward hook (collect output)
            handle_post = block.register_forward_hook(self._make_post_hook(layer_idx))
            self.handles.append(handle_post)
        
        return len(blocks)
    
    def remove_hooks(self):
        """Remove all registered hooks"""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
    
    def get_layer_hidden_states(self):
        """
        Get collected hidden states.
        
        Returns:
            dict: {
                'inputs': {layer_idx: tensor},
                'outputs': {layer_idx: tensor}
            }
        """
        return {
            'inputs': dict(self.layer_inputs),
            'outputs': dict(self.layer_outputs)
        }
    
    def compute_layer_similarities(self, token_indices=None):
        """
        Compute cosine similarity between adjacent layer outputs.
        
        Args:
            token_indices: Optional, specify token positions to analyze (list or None for all)
        
        Returns:
            dict: {
                'adjacent_similarities': [(layer_i, layer_i+1, similarity), ...],
                'per_token_similarities': {layer_pair: [sim_per_token]},  # if token_indices provided
            }
        """
        n_layers = len(self.layer_outputs)
        if n_layers < 2:
            return {'adjacent_similarities': [], 'per_token_similarities': {}}
        
        adjacent_sims = []
        per_token_sims = {}
        
        for i in range(n_layers - 1):
            if i not in self.layer_outputs or (i + 1) not in self.layer_outputs:
                continue
            
            out_i = self.layer_outputs[i]      # (B, L, D)
            out_j = self.layer_outputs[i + 1]  # (B, L, D)
            
            # Global cosine similarity (computed after flattening)
            flat_i = out_i.reshape(-1, out_i.shape[-1])  # (B*L, D)
            flat_j = out_j.reshape(-1, out_j.shape[-1])
            
            # Normalize
            norm_i = F.normalize(flat_i, p=2, dim=-1)
            norm_j = F.normalize(flat_j, p=2, dim=-1)
            
            # Average cosine similarity
            cos_sim = (norm_i * norm_j).sum(dim=-1).mean().item()
            adjacent_sims.append((i, i + 1, cos_sim))
            
            # Per-token similarity
            if token_indices is not None:
                # (B, L, D) -> select specific tokens
                per_token_sim = []
                for t_idx in token_indices:
                    if t_idx < out_i.shape[1]:
                        tok_i = out_i[:, t_idx, :]  # (B, D)
                        tok_j = out_j[:, t_idx, :]
                        tok_norm_i = F.normalize(tok_i, p=2, dim=-1)
                        tok_norm_j = F.normalize(tok_j, p=2, dim=-1)
                        tok_sim = (tok_norm_i * tok_norm_j).sum(dim=-1).mean().item()
                        per_token_sim.append(tok_sim)
                per_token_sims[(i, i + 1)] = per_token_sim
        
        return {
            'adjacent_similarities': adjacent_sims,
            'per_token_similarities': per_token_sims
        }
    
    def compute_input_output_similarity(self, layer_idx):
        """
        Compute cosine similarity between a layer's input and output.
        
        This represents how much the layer "changes" the hidden states.
        
        Args:
            layer_idx: Layer index
        
        Returns:
            float: Cosine similarity
        """
        if layer_idx not in self.layer_inputs or layer_idx not in self.layer_outputs:
            return None
        
        inp = self.layer_inputs[layer_idx]   # (B, L, D)
        out = self.layer_outputs[layer_idx]  # (B, L, D)
        
        flat_inp = inp.reshape(-1, inp.shape[-1])
        flat_out = out.reshape(-1, out.shape[-1])
        
        norm_inp = F.normalize(flat_inp, p=2, dim=-1)
        norm_out = F.normalize(flat_out, p=2, dim=-1)
        
        cos_sim = (norm_inp * norm_out).sum(dim=-1).mean().item()
        return cos_sim


@torch.no_grad()
def generate_with_dual_cache_hooked(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking="low_confidence", mask_id=126336, threshold=None, factor=None,
    collector: LayerHiddenStatesCollector = None,
    collect_per_step=False
):
    """
    Hooked version of generate_with_dual_cache for collecting hidden states from each layer.
    
    Functionally identical to the original, with additional support for collecting
    intermediate layer information via collector.
    
    Args:
        model, prompt, steps, gen_length, block_length, temperature, 
        remasking, mask_id, threshold, factor: Same as generate_with_dual_cache
        
        collector: LayerHiddenStatesCollector instance for collecting hidden states.
                   If None, behavior is identical to original version.
        
        collect_per_step: If True, save hidden states snapshot after each step
                          (for detailed analysis, but uses more memory)
    
    Returns:
        If collector is None:
            (x, nfe) - same as original
        If collector is not None:
            (x, nfe, step_hidden_states) 
            where step_hidden_states is a list, each element is the corresponding step's 
            {'inputs': {...}, 'outputs': {...}} (only when collect_per_step=True)
    """
    B = prompt.shape[0]
    Lp = int(prompt.shape[1])
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :Lp] = prompt

    nfe = 0
    step_hidden_states = []  # Collect hidden states for each step

    for nb in range(num_blocks):
        s = Lp + nb * block_length
        e = s + block_length

        block_mask_index = (x[:, s:e] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        # 1) Warm KV-cache
        if collector is not None:
            collector.clear()
        
        out_full = model(x, use_cache=True)
        past_key_values = out_full.past_key_values
        nfe += 1

        if collector is not None and collect_per_step:
            step_hidden_states.append(collector.get_layer_hidden_states())

        replace_position = torch.zeros_like(x, dtype=torch.bool)
        replace_position[:, s:e] = True

        global_mask_index = (x == mask_id)
        global_mask_index[:, e:] = False

        if factor is None:
            quota0 = None if threshold is not None else num_transfer_tokens[:, 0]
            x0, transfer_index = get_transfer_index(
                out_full.logits, temperature, remasking, global_mask_index, x, quota0, threshold
            )
        else:
            x0, transfer_index = get_transfer_index_dynamic(
                out_full.logits, temperature, remasking, global_mask_index, x, None, factor
            )

        x = torch.where(transfer_index, x0, x)

        # 2) Semi-autoregressive refinement
        for i in range(1, steps_per_block):
            if (x[:, s:e] == mask_id).sum() == 0:
                break
            
            if collector is not None:
                collector.clear()
            
            logits_blk = model(
                x[:, s:e], past_key_values=past_key_values, use_cache=True, replace_position=replace_position
            ).logits

            if collector is not None and collect_per_step:
                step_hidden_states.append(collector.get_layer_hidden_states())

            mask_blk = (x[:, s:e] == mask_id)

            if factor is None:
                quota_i = None if threshold is not None else num_transfer_tokens[:, i]
                x0_blk, transfer_idx_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], quota_i, threshold
                )
            else:
                x0_blk, transfer_idx_blk = get_transfer_index_dynamic(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], None, factor
                )

            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_idx_blk, x0_blk, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)

            nfe += 1

    if collector is None:
        return x, nfe
    else:
        return x, nfe, step_hidden_states


def compute_all_layer_similarities(collector: LayerHiddenStatesCollector):
    """
    Convenience function: Compute and return all inter-layer similarity analysis results.
    
    Args:
        collector: LayerHiddenStatesCollector with collected data
    
    Returns:
        dict: {
            'adjacent_output_similarities': [(i, i+1, sim), ...],
            'input_output_similarities': {layer_idx: sim, ...}
        }
    """
    # Adjacent layer output similarities
    adj_sims = collector.compute_layer_similarities()['adjacent_similarities']
    
    # Input-output similarity for each layer
    io_sims = {}
    for layer_idx in collector.layer_outputs.keys():
        sim = collector.compute_input_output_similarity(layer_idx)
        if sim is not None:
            io_sims[layer_idx] = sim
    
    return {
        'adjacent_output_similarities': adj_sims,
        'input_output_similarities': io_sims
    }


if __name__ == '__main__':
    main()
