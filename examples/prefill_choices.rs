//! Score single-token A/B/C alternatives after batched prefill. JSONL rows use prompt and answer.
use rwkv_rsv::{
    backend::{create_backend, detect_backend},
    gpu_model::GpuModel,
    tokenizer::Tokenizer,
};
use serde::Deserialize;
use std::error::Error;

#[derive(Deserialize)]
struct Question {
    prompt: String,
    answer: String,
}

fn main() -> Result<(), Box<dyn Error>> {
    let tokenizer = Tokenizer::new(&std::fs::read_to_string(std::env::var("VOCAB_JSON")?)?)?;
    let questions = std::fs::read_to_string(std::env::var("PREFILL_CHOICES")?)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Question>, _>>()?;
    if questions.is_empty() {
        return Err("empty question set".into());
    }
    let mut model = GpuModel::from_safetensors(
        create_backend(detect_backend())?,
        &std::env::var("MODEL_PATH")?,
    )?;
    let mut correct = 0;
    let mut state = model.create_batch_state(2)?;
    if !questions.len().is_multiple_of(2) {
        return Err("expected pairs of questions".into());
    }
    for (group, rows) in questions.chunks_exact(2).enumerate() {
        model.reset_state_of(&state)?;
        let mut prompts = Vec::new();
        let mut last = Vec::new();
        let mut candidates = Vec::new();
        for q in rows {
            let mut ids = tokenizer.encode(q.prompt.as_bytes())?;
            let mut choices = Vec::new();
            for label in ["A", "B", "C"] {
                let all = tokenizer.encode(format!("{}{label}", q.prompt).as_bytes())?;
                if !all.starts_with(&ids) || all.len() != ids.len() + 1 {
                    return Err("candidate must extend prefix by a single token".into());
                }
                choices.push(*all.last().unwrap() as usize);
            }
            last.push(vec![ids.pop().ok_or("empty prompt")?]);
            prompts.push(ids);
            candidates.push(choices);
        }
        model.forward_seq_batch_chunk(&mut state, &prompts, 768)?;
        let logits = model.batch_step_logits(&mut state, &last)?;
        for (i, q) in rows.iter().enumerate() {
            let row = &logits[i * model.info().num_vocab..];
            let scores = candidates[i].iter().map(|&id| row[id]).collect::<Vec<_>>();
            let pick = (0..3)
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .unwrap();
            let label = ["A", "B", "C"][pick];
            correct += usize::from(label == q.answer);
            println!(
                "item={} prediction={label} gold={} scores={scores:?}",
                group * 2 + i,
                q.answer
            );
        }
    }
    println!("accuracy={correct}/{}", questions.len());
    Ok(())
}
