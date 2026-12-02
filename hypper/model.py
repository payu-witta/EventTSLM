import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from momentfm import MOMENTPipeline
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from transformers import GPT2Model, RobertaModel, RobertaTokenizer


class HYPPER(nn.Module):
    def __init__(self, bert, moment, gpt, seq_len, pred_len, d, window, stride, no_text=False):
        super().__init__()
        self.seq_len, self.pred_len = seq_len, pred_len
        self.window, self.stride = window, stride
        self.d = d
        self.no_text = no_text
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.gpt_model = GPT2Model.from_pretrained(gpt)
        self.gpt_model.drop.to(self.device)
        for layer in self.gpt_model.h:
            layer.to(self.device)
        self.gpt_model.ln_f.to(self.device)
        h = self.gpt_model.ln_f.normalized_shape[0]

        self.bert_model = RobertaModel.from_pretrained(bert).to(self.device)
        self.tokenizer = RobertaTokenizer.from_pretrained(bert)
        self.bert_linear = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, 768), nn.ReLU()).to(self.device)

        self.moment_model = MOMENTPipeline.from_pretrained(pretrained_model_name_or_path=moment, model_kwargs={"task_name": "embedding"}, cache_dir="moment_model").to(self.device)
        self.moment_model.init()

        self.embed_project = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 768)).to(self.device)
        self.fuse_project = nn.Sequential(nn.Linear(2 * 768, 1024), nn.GELU(), nn.Linear(1024, 768)).to(self.device)
        self.output_project = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Dropout(p=0.1), nn.Linear(h, d * pred_len)).to(self.device)
        n = seq_len * d
        self.residual_project = nn.Sequential(nn.Linear(n, n), nn.GELU(), nn.Linear(n, n), nn.GELU(), nn.Linear(n, 768)).to(self.device)

    def text_embedding(self, text):
        ids = self.tokenizer(text, return_tensors="pt")["input_ids"][0]
        chunks = []
        for start in range(0, len(ids), self.stride):
            tokens = ids[start:start + self.window].unsqueeze(0).to(self.device)
            chunks.append(torch.mean(self.bert_model(tokens).last_hidden_state.squeeze(0), dim=0).unsqueeze(0).cpu())
            torch.cuda.empty_cache()
        return torch.mean(torch.cat(chunks, dim=0), dim=0).float().to(self.device)

    def forward(self, texts, seq):
        if not self.no_text:
            text = torch.cat([self.bert_linear(self.text_embedding(t)).unsqueeze(0) for t in texts], dim=0)
        seq = seq.float().to(self.device)
        series = self.embed_project(self.moment_model(x_enc=seq).embeddings)
        series = series + self.residual_project(seq.reshape(-1, self.seq_len * self.d))
        if self.no_text:
            x = series
        else:
            x = self.fuse_project(torch.stack((text, series), dim=1).reshape(len(series), -1))

        x = self.gpt_model.drop(x).unsqueeze(1)
        for layer in self.gpt_model.h:
            x = layer(x)[0]
        x = self.gpt_model.ln_f(x)
        # row by row, batching changes the dropout draws
        return torch.cat([self.output_project(row).reshape(1, self.d, self.pred_len) for row in x], dim=0)

    def parts(self):
        return {
            "gpt_state_dict": self.gpt_model,
            "moment_state_dict": self.moment_model,
            "bert_state_dict": self.bert_model,
            "bert_linear_state_dict": self.bert_linear,
            "embed_project_state_dict": self.embed_project,
            "fuse_project_state_dict": self.fuse_project,
            "output_project_state_dict": self.output_project,
            "residual_project_state_dict": self.residual_project,
            "gpt_ln_f_state_dict": self.gpt_model.ln_f
        }

    def save(self, path):
        torch.save({k: m.state_dict() for k, m in self.parts().items()} | {"metadata": {}}, path)
        print(f"Model saved to {path}")
        folder = os.path.join(os.path.dirname(path), "tokenizer")
        self.tokenizer.save_pretrained(folder)
        print(f"Tokenizer saved to {folder}")

    def load(self, path):
        ckpt = torch.load(path)
        for k, m in self.parts().items():
            m.load_state_dict(ckpt[k])
        self.tokenizer = RobertaTokenizer.from_pretrained(os.path.join(Path(path).parent, "tokenizer"))
        print(f"Model loaded from {path}")


def train(model, train_loader, test_loader, vali_loader, num_epochs, output_path):
    model.train()
    for p in model.parameters():
        p.requires_grad = True
    for m in (model.gpt_model.wte, model.gpt_model.wpe, model.bert_model, model.moment_model):
        for p in m.parameters():
            p.requires_grad = False
    for p in model.bert_model.pooler.parameters():
        p.requires_grad = True

    mse_fn = nn.MSELoss()
    mae_fn = nn.L1Loss()
    optimizer = optim.Adam([
        {"params": model.gpt_model.h.parameters(), "lr": 1e-5},
        {"params": model.gpt_model.ln_f.parameters(), "lr": 1e-5},
        {"params": model.fuse_project.parameters(), "lr": 5e-7},
        {"params": model.bert_linear.parameters(), "lr": 5e-7},
        {"params": model.moment_model.parameters(), "lr": 1e-6},
        {"params": model.bert_model.parameters(), "lr": 5e-7},
        {"params": model.embed_project.parameters(), "lr": 1e-5},
        {"params": model.output_project.parameters(), "lr": 1e-5},
        {"params": model.residual_project.parameters(), "lr": 1e-5}
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.8)

    out = Path(output_path)
    log = []

    def report(line):
        print(line)
        log.append(line + "\n")

    best = float("inf")
    for epoch in range(num_epochs):
        total = 0
        for texts, _, _, seq, pred in train_loader:
            output = model(texts, seq)
            target = pred.float().to(torch.device("cuda"))
            loss = mse_fn(target, output.float()) + mae_fn(target, output.float())
            optimizer.zero_grad()
            loss.backward(retain_graph=True)
            optimizer.step()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            total += loss.item()
            report(f"Step in Epoch: {epoch + 1}/{num_epochs}, loss: {loss}")
        scheduler.step()
        report(f"Epoch: {epoch + 1}/{num_epochs}, loss: {total / len(train_loader)}")

        vali = test(model, vali_loader)
        held = test(model, test_loader)
        report(f"Vali Combined Loss: {vali[0]}, Vali MSE Loss: {vali[1]}, Vali MAE Loss: {vali[2]}\nTest Combined loss: {held[0]}, Test MSE Loss: {held[1]}, Test MAE Loss: {held[2]}")

        out.mkdir(parents=True, exist_ok=True)
        if vali[1] < best:
            best = vali[1]
            model.save(str(out / "best_model.pth"))
            report(f"Saving Best Model @ iter{epoch + 1}")
        model.save(str(out / "lastest_model.pth"))
        (out / "log.txt").write_text("".join(log))


def test(model, loader):
    model.eval()
    mse_fn = nn.MSELoss()
    mae_fn = nn.L1Loss()
    combined, mse, mae = 0, 0, 0
    with torch.no_grad():
        for texts, _, _, seq, pred in tqdm(loader, desc="Testing", ncols=100, dynamic_ncols=True):
            output = model(texts, seq)
            target = pred.to(model.device)
            a, b = mse_fn(output, target), mae_fn(output, target)
            combined += (a + b).item()
            mse += a.item()
            mae += b.item()
    n = len(loader)
    return combined / n, mse / n, mae / n
