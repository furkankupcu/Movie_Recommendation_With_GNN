# Movie Recommendation with Graph Neural Networks

Kullanıcı–film puanlarını **iki parçalı bir graf** olarak modelleyip **Graph Convolutional Network (GCN)** ile puan tahmin eden ve kişiye özel film önerileri çıkaran bir öneri sistemi.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.x-3C2179)](https://pyg.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](movie-recommendation-with-gnn.ipynb)

---

## 📊 Sonuçlar

MovieLens Latest Small üzerinde, modelin **hiç görmediği %10'luk test** puanlarıyla. Tek bir veri ayrımı şanslı ya da şanssız olabileceği için ana sonuç **5 farklı tohumun** (her birinde veri ayrımı ve başlangıç değerleri farklı) ortalamasıdır:

| Model | Test RMSE ↓ (5 tohum, ort. ± std) | Basit modelden farkı |
|---|---|---|
| Ortalama (herkese ~3.5 yıldız) | 1.0473 ± 0.0082 | — |
| Kullanıcı + film eğilimi (bias) | 0.8762 ± 0.0079 | 0 |
| GNN, sızıntılı eğitim (önceki yöntem) | 0.8725 ± 0.0058 | 0.0037 |
| **GNN (bu proje)** | **0.8638 ± 0.0053** | **0.0125** |

- RMSE yıldız ölçeğindedir (0.5–5); 0.86, tahminin gerçek puandan ortalama ~0.86 yıldız saptığı anlamına gelir.
- GNN, güçlü bir karşılaştırma modeli olan "kullanıcı + film eğilimi"ni **5 tohumun 5'inde** geçiyor. Kazanç ~%1.4 RMSE; küçük ama tutarlı.
- Notebook'taki adım adım çalıştırma (tohum 42) test RMSE'si 0.8470 veriyor (basit model 0.8622). Bu tohum ortalamadan biraz şanslı; karşılaştırma için 5 tohumun ortalamasını kullanın.

<img src="docs/training_curve.png" alt="Eğitim eğrisi" width="640">

**Örnek öneriler** (kullanıcı 2; eğitim verisinde en az 20 kez puanlanmış ve kullanıcının izlemediği filmler arasından):

| # | Film | Tahmini puan |
|---|---|---|
| 1 | The Philadelphia Story (1940) | 4.48 |
| 2 | Dr. Strangelove (1964) | 4.46 |
| 3 | Lawrence of Arabia (1962) | 4.44 |
| 4 | The Godfather (1972) | 4.41 |
| 5 | Rear Window (1954) | 4.41 |

---

## 🧭 Nasıl çalışır?

```mermaid
flowchart LR
    R[("ratings.csv")] --> S["%80 eğitim<br/>%10 doğrulama<br/>%10 test"]
    S -->|eğitim puanları| G["İki parçalı graf<br/>kullanıcı ⇄ film<br/>ağırlık = puan<br/>(eğitimde %30'u gizlenir)"]
    G --> E["Kodlayıcı<br/>Embedding + 2 × GCNConv"]
    E --> D["Kenar çözücü<br/>MLP([u, f, u×f]) + eğilimler"]
    D --> P["Puan tahmini<br/>(0.5 – 5 yıldız)"]
    P --> O["Top-K öneri<br/>(izlenmemiş filmler)"]
```

1. **Veri ayrımı:** Puanlar rastgele %80 eğitim, %10 doğrulama ve %10 test olarak ayrılır. Graf yalnızca eğitim puanlarıyla kurulur; test puanları modele hiçbir aşamada sızmaz.
2. **Graf:** Kullanıcılar ve filmler düğümdür, her puan iki yönlü bir kenardır ve puan kenar ağırlığı olarak kullanılır.
3. **Kodlayıcı:** Her düğümün öğrenilen bir gömme vektörü (`nn.Embedding`, 128 boyut) vardır. İki `GCNConv` katmanı bu vektörü komşu düğümlerden gelen bilgiyle zenginleştirir; katman çıktılarının ortalaması alınır.
4. **Kenar çözücü:** Bir kullanıcı–film çifti için `[kullanıcı, film, kullanıcı × film]` vektörlerinden küçük bir MLP ile puan tahmin edilir. Buna genel ortalama ile öğrenilen kullanıcı ve film eğilimleri eklenir.
5. **Eğitim:** MSE kaybı, AdamW, dropout 0.5. **Sızıntısız eğitim:** Her epoch'ta eğitim puanlarının rastgele %30'u mesajlaşma grafından çıkarılır ve kayıp yalnızca bu puanlarda hesaplanır. Böylece model, tahmin edeceği puanı kenar ağırlığı olarak "görmeden" tahmin etmeyi öğrenir; değerlendirmedeki durumla aynı. Doğrulama ve testte eğitim grafının tamamı kullanılır. Doğrulama RMSE'si 20 epoch iyileşmezse eğitim durur ve en iyi model geri yüklenir.
6. **Öneri:** Kullanıcının puanlamadığı her film için puan tahmin edilir. En az `min_ratings` kez puanlanmış filmler arasından en yüksek tahminliler önerilir.

---

## 🚀 Çalıştırma

### Veri seti

[MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) veri setini GroupLens'ten indirin ve `data/` klasörüne açın:

```bash
mkdir -p data
```

```bash
curl -L -o data/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
```

```bash
unzip data/ml-latest-small.zip -d data
```

Veri depoya eklenmez: MovieLens lisansı yeniden dağıtıma izin vermiyor. Notebook verinin yerini otomatik bulur:

- Kaggle'da: `/kaggle/input/movielens100k`
- Yerelde: `data/ml-latest-small`
- Başka bir klasördeyse yolu `MOVIELENS_DIR` ortam değişkeniyle verin.

### Yerelde

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook movie-recommendation-with-gnn.ipynb
```

CPU'da ana eğitim yaklaşık 1 dakika, 5 tohumlu sağlamlık kontrolü (8. bölüm) yaklaşık 10 dakika sürer; GPU varsa otomatik kullanılır. Sağlamlık kontrolünü kısaltmak için `N_SEEDS` değerini düşürün.

### Kaggle / Colab

Notebook'u yükleyin, ilk hücredeki `%pip install torch-geometric` satırının yorumunu kaldırın ve MovieLens veri setini ekleyin.

---

## 🛠️ İlk sürümdeki hatalar ve düzeltmeler

İlk sürümün raporladığı RMSE (0.31) iyi görünüyordu, ancak model öneri yapamıyordu. Aynı kodu yeniden çalıştırarak doğrulanan sorunlar:

| Sorun | Etkisi | Düzeltme |
|---|---|---|
| Tahmin `out[edge_index[0]]` ile yalnızca **kullanıcı** düğümünden alınıyordu | Film hiç hesaba katılmıyordu; bir kullanıcının **bütün filmleri aynı puanı** alıyordu. Örneğin kullanıcı 2'nin puanladığı 29 filmde tek bir tahmin değeri vardı. | Kullanıcı ve filmi birlikte kullanan kenar çözücü |
| Kenarlar yalnızca kullanıcı → film yönündeydi | Kullanıcılar filmlerden hiç bilgi almıyordu | İki yönlü graf (`to_undirected`) |
| Eğitim/test ayrımı yoktu (`train_test_split` içe aktarılmış ama kullanılmamıştı) | Raporlanan RMSE bir eğitim hatasıydı | %80 / %10 / %10 ayrım, test verisi modele sızmıyor |
| RMSE 0–1 aralığına normalize puanlarda raporlanıyordu | 0.31, yıldız ölçeğinde **≈1.25** eder; herkese ortalama puanı vermekten (≈1.04) bile kötüydü | Bütün ölçümler yıldız ölçeğinde ve karşılaştırma modelleriyle birlikte |
| `get_recommendations` modeli yalnızca "kullanıcı → izlenmemiş filmler" kenarlarından oluşan yeni bir grafla çalıştırıyor, düğüm çıktılarını film listesiyle sırayla eşliyordu | Filmlere çoğu zaman **kullanıcı düğümlerinin** çıktıları atanıyordu; öneriler rastgeleydi | Eğitim grafiğiyle kodlama, her aday film için kenar tahmini |
| Normalize puan değişkeninin üzerine yazıldığı için geri ölçekleme işlevsizdi | "Estimated Rating: 0.48" gibi yıldız olmayan değerler gösteriliyordu | Tahminler doğrudan yıldız ölçeğinde |
| Düğüm özellikleri `torch.eye(10.334)` ile kimlik matrisi olarak verilmişti | ~400 MB bellek | Aynı işi gören `nn.Embedding` |
| Veri PySpark ile okunup hemen `.collect()` ile tek makineye çekiliyordu; RAPIDS ayarları eklentisi kurulmadığı için etkisizdi | Gereksiz JVM ve ~300 MB kurulum | pandas |
| Eğitimde model, tahmin edeceği puanı mesajlaşmada kenar ağırlığı olarak görüyordu (düzeltilmiş ilk sürümde de) | Basit modele göre kazanç küçük ve tohuma bağlıydı (0.0037; bir tohumda basit model daha iyiydi) | Sızıntısız eğitim: kazanç 0.0125, 5 tohumun 5'inde |
| Sonuç tek bir tohumla raporlanıyordu | Tohum 42 ortalamadan şanslı; fark olduğundan büyük görünüyordu | 5 tohumun ortalaması ve standart sapması |

---

## ⚠️ Sınırlamalar

- Puanlar rastgele ayrıldı. Gerçek bir öneri sisteminde zamana göre ayrım (geçmişle eğitip gelecekle test) daha gerçekçi bir ölçüm verir.
- Hiç puan vermemiş yeni kullanıcılar ve hiç puanlanmamış filmler için model tahmin yapamaz (soğuk başlangıç problemi).
- Bu veri boyutunda GNN'in basit eğilim modeline göre kazancı küçük (~%1.4 RMSE). Daha büyük veri setlerinde graf yapısından gelen bilginin katkısı genellikle artar.
- Denenmedi: mini-batch eğitim, gizlenen kenar oranının (%30) taranması ve "ilk 10 öneri" gibi sıralama ölçüleri (Precision@K, NDCG). Model puan tahmini için eğitildi; sıralama kalitesi ayrıca ölçülmedi.

## 📁 Proje yapısı

```text
├── movie-recommendation-with-gnn.ipynb   # Veri, model, eğitim, sonuçlar, öneriler ve 5 tohumlu sağlamlık kontrolü
├── docs/training_curve.png               # README görseli
├── requirements.txt
└── README.md
```

## 🙏 Teşekkür

- [MovieLens](https://grouplens.org/datasets/movielens/): F. Maxwell Harper ve Joseph A. Konstan. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4 (2015).
- [PyTorch Geometric](https://pyg.org/)
