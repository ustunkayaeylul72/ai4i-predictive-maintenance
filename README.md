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

## Kaynak

S. Matzka (2020), AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository.
https://doi.org/10.24432/C5HS5C • CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
ai4i2020.csv özgün haliyle dağıtılmıştır. Türetilmiş değişkenler çalışma sırasında üretilir.
