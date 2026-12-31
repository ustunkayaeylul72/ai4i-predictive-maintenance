# AI4I 2020 | Kestirimci bakım

Bu çalışma sentetik makine kayıtlarından arıza sınıfını tahmin eder. Gerçek zamanlı üretim sistemi veya arızaya kalan süre tahmini değildir.

## Sonuçlar

Beş katlı validasyonda rastgele orman ek özelliklerle 0,887 F1 elde etti. Eşik 0,50 olarak sabitlendi. Bağımsız testte 68 arızanın 55’i yakalandı, 13’ü kaçtı ve 2 yanlış alarm oluştu. Precision 0,965, recall 0,809 ve F1 0,880. +3 K simülasyonunda alarm oranı %2,85’ten %13,15’e çıktı. Müdahale sonrası doğrulanmış etiket bulunmadığından bu değişim performans ölçüsü değildir.

[Rapor](RAPOR.pdf) · [Validasyon](validation.csv) · [MLflow](mlflow.png) · [Uygulama](app.png)

## Kurulum

Python 3.12 ile proje dizininde bir sanal ortam oluşturun. Windows PowerShell örneği

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

macOS ve Linux için python3.12 -m venv .venv çalıştırın ve devamında .venv/bin/python kullanın.
Uygulama http://localhost:8501 adresinde açılır. Type ve beş sensör değerini değiştirince karar otomatik yenilenir. Skor kalibre edilmemiştir. Hazır modelle eğitim adımını beklemeden deneyebilirsiniz. Yalnız güvenilir joblib dosyalarını açın.

## Deneyi yeniden üretme

    .\.venv\Scripts\python.exe train.py
    .\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri ./mlruns

http://127.0.0.1:5000 üzerinde AI4I deneyini seçin. Yeni eğitim altı kayıt ekler, model ve CSV dosyalarını yeniler. WIN seçilen koşudur. MLflow içinde candidate.joblib eşik dahil işlem hattını ve sürüm bilgisini içerir. sensors.py aynı dizinde olmalıdır. Yerel mlruns klasörü pakete dahil edilmez. Yeniden çalıştırınca run kimlikleri değişir.

## Deneyin akışı

1. train.py veri dosyasının SHA-256 değerini kontrol eder. sensors.py sadece izin verilen altı alanı alır. Ürün tipi one-hot yöntemiyle kodlanır, sayılar standartlaştırılır. Dönüşümler her eğitim katında öğrenilir.
2. Tabakalı %80 eğitim ve %20 test ayrımı yapılır. Beş katlı validasyonda her eğitim satırının kat dışı skoru elde edilir. Her algoritma için iki parametre ve iki girdi seçeneğiyle toplam 120 kat eğitimi yapılır. Aynı skorlar üzerinde 19 karar eşiği değerlendirilir.
3. grid.csv tüm seçenekleri, validation.csv her algoritmanın en iyi ayarını içerir. F1 eşitliğinde recall ve sonra AP kullanılır. FE sütunları sıcaklık farkı, güç ve aşınma ile torkun çarpımıdır.
4. model.joblib tüm eğitim verisine uydurulmuş kazananı içerir. test.csv yalnızca bu modelin son ölçümüdür. drift.csv ve drift.png test kopyasına +3 K müdahalesinin alarm yüküne etkisini gösterir. Etiketler bu senaryo için doğrulanmadı.

## Aşırı öğrenme incelemesi

Sanal ortamda **python audit.py** çalıştırın. Betik aynı 8.000 geliştirme kaydını ayırır, kayıtlı işlem hattını öğrenilmiş ağırlıklar olmadan kopyalar. Test verisi üzerinde tahmin üretmez. MLflow deneyi AI4I-audit altında ayrı tutulur.

| Yaklaşım | Eğitim F1 | Validasyon F1 | Fark | Recall |
| --- | ---: | ---: | ---: | ---: |
| İlk rastgele orman | 1,0000 | 0,8864 | 11,36 puan | 0,8081 |
| Sınırlı orman seçimi | 0,9453 | 0,8996 | 4,56 puan | 0,8303 |

Buradaki değerler beş katın aritmetik ortalamasıdır. İlk seçim tablosunun F1 değeri tüm kat dışı tahminlerden birlikte hesaplandığı için biraz farklıdır. İlk altı modelin ayarları bu veride seçildi, dolayısıyla diagnostics.csv keşif amaçlıdır. Örneğin tek ağaçta ortalama eğitim F1 0,917 ve validasyon F1 0,883. Lojistik regresyonun küçük farkı tek başına yeterli değil, her iki puanı da yaklaşık 0,50.

![Öğrenme eğrisi](learning.png)

İlk ormanda 800'den 6.400 kayda geçince validasyon F1 0,653'ten 0,886'ya çıktı. Grafikteki çubuklar katlar arası bir standart sapma gösterir. Veriler learning.csv içindedir.

Sınırlı orman için her dış katın sadece eğitim bölümünde üç iç kat, sekiz yapılandırma ve 19 eşik kullanıldı. inner.csv iç aramayı, nested.csv dış sonuçları içerir. Dış F1 aralığı 0,878–0,932. Beş katın dördünde ilk modelden yüksek, birinde eşit çıktı. Bu fark kesin üstünlük kanıtı değildir. İç içe doğrulama yalnızca sınırlı orman ayar seçimini kapsar, önceki altı algoritmanın seçimini tekrarlamaz.

Tüm geliştirme verisiyle son iç aramada 150 ağaç, en fazla 14 derinlik, bölme için en az 6 kayıt, yaprakta en az 2 kayıt, max_features=0.8 ve 0,45 karar eşiği seçildi. **challenger.joblib** bu adaydır. Dış kat puanları seçim yöntemini değerlendirir. Bu dosyanın bağımsız test puanı henüz yoktur. İlk modelin test ve kayma sonuçları model.joblib ile çalışan uygulamaya aittir. Yeni adayı doğrulamak için daha önce görülmemiş etiketli kayıtlar gerekir.

## Daha güçlü sınırlama deneyi

**python regularize.py** aynı beş dış katta 80 ağaç, ağaç başına %80 örnekleme, altı ayar ve 13 eşik dener. Her dış eğitim bölümündeki üç iç katta en yüksek F1’e en fazla 0,005 uzaklıktaki seçeneklerden önce recall’u yüksek, eşitlikte eğitim farkı küçük olan seçilir. regularized_search.csv içinde 1–5 dış katları, 6 ise tüm geliştirme verisindeki son aramayı gösterir. regularized.csv yalnız dış kat ölçümlerini içerir. regularized.joblib ayrı bir adaydır (derinlik 10, yaprakta en az 3 kayıt, eşik 0,40).

Eğitim F1 ortalaması 0,9228, validasyon F1 ortalaması 0,8911, recall 0,8339 ve precision 0,9581 oldu. Ortalama fark 3,17 puana düştü. Önceki adayın 4,56 puanlık farkına göre azalma esas olarak eğitim skorunun gerilemesinden geliyor. Aynı 8.000 kat dışı tahminde bir ek arıza karşılığında altı ek yanlış alarm oluştu. Sadece kaçırılan arıza ve yanlış alarm maliyetleri hesaba katılırsa bir arızayı kaçırmak altı yanlış alarmdan daha pahalı olduğunda bu sonuç avantajlıdır. Tek vakalık fark yeni veriye genellenemez. Aynı katlar tekrar incelendiği için bu keşif amaçlı bir kıyastır. Test kümesi bu deneyde kullanılmadı.

## Kaynak

S. Matzka (2020), AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository.
https://doi.org/10.24432/C5HS5C • CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
ai4i2020.csv özgün haliyle dağıtılmıştır. Türetilmiş değişkenler çalışma sırasında üretilir.
