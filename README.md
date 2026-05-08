# GPT-2 Sample: tokenizer から forward 計算まで手で追う教材

GPT の基礎を「短時間で手触り感を持って理解する」ための日本語 notebook 集です。

Stephen Wolfram 氏の記事や Wolfram Neural Net Repository の GPT-2 notebook は情報量が多いため、このリポジトリでは GPT-2 を題材にして、次の3点に絞って確認します。

1. 文字列が GPT-2 tokenizer によって `input_ids` になるまで
2. `input_ids` を GPT-2 に入れると hidden states / logits / 次 token 予測がどう出るか
3. `GPT2LMHeadModel(**inputs)` の内部計算を、重みを取り出して順番に再現するとどうなるか

この教材の notebook 草案は、ChatGPT の GPT-5.5 を使って生成し、人間が公開用に整理したものです。

## Notebooks

| 順番 | notebook | 理解する対象 | 到達できる理解 |
| --- | --- | --- | --- |
| 1 | [`gpt2_tokenizer_step_by_step_v7.ipynb`](gpt2_tokenizer_step_by_step_v7.ipynb) | 文字列が `input_ids` になるまで | GPT-2 tokenizer が単語分割ではなく、UTF-8 byte、byte-to-unicode、BPE merge、token id の規則で動くこと |
| 2 | [`gpt2_wolfram_equivalent_hf_v2_lm_model_only.ipynb`](gpt2_wolfram_equivalent_hf_v2_lm_model_only.ipynb) | `input_ids` をモデルに入れた後の出力 | token embedding、hidden states、logits、softmax、top-k 予測、生成結果の意味 |
| 3 | [`gpt2_manual_forward_logits_hidden_states.ipynb`](gpt2_manual_forward_logits_hidden_states.ipynb) | `GPT2LMHeadModel(**inputs)` の内部計算 | LayerNorm、causal self-attention、MLP、residual connection、lm_head によって hidden states と logits が作られる流れ |

## 対象読者

- GPT / Transformer の入門者
- tokenizer、hidden states、logits という言葉を見たことはあるが、実体を手で確認したい人
- Hugging Face Transformers の `GPT2LMHeadModel` が何を返しているのかを、shape と数値で確認したい人

## 実行方法

### Google Colab

各 notebook を Colab にアップロードして、先頭付近の install セルのコメントを外して実行してください。

```python
!pip install transformers torch pandas matplotlib regex huggingface_hub
```

### ローカル

Python 3.10 以上を想定しています。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

初回実行時に Hugging Face Hub から `gpt2` の tokenizer / model files をダウンロードします。

## 注意

- GPT-2 は古い小型モデルですが、GPT 系モデルの基本的な入出力を観察する教材として扱いやすいため採用しています。
- notebook の出力は、ライブラリやモデルファイルのバージョン差で細部が変わる可能性があります。
- この教材は仕組みの理解を目的としています。性能評価、最新モデル比較、実運用の推奨構成を目的にしたものではありません。

## 参考リンク

- [GPT2 Transformer Trained on WebText Data - Wolfram Neural Net Repository](https://resources.wolframcloud.com/NeuralNetRepository/resources/GPT2-Transformer-Trained-on-WebText-Data/)
- [What Is ChatGPT Doing ... and Why Does It Work? - Stephen Wolfram Writings](https://writings.stephenwolfram.com/2023/02/what-is-chatgpt-doing-and-why-does-it-work/)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)

## License

MIT License. See [`LICENSE`](LICENSE).
