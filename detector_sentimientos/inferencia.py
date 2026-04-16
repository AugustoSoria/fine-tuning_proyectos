from transformers import pipeline

MODELO_PATH = "./modelo_sentimientos"

FRASES = [
    "This movie was absolutely wonderful!",
    "I hated every single minute of it.",
    "It was okay, nothing special.",
    "The acting was decent but the plot was terrible.",
    "I would definitely recommend this to everyone!",

    "This product exceeded all my expectations, I highly recommend it",
    "Excellent customer service, they solved my problem within minutes.",
    "The quality is incredible for the price, very satisfied with my purchase.",
    "I loved the experience, I would definitely shop here again.",
    "The shipping was super fast and the product arrived in perfect condition.",
    "Terrible service, I waited two weeks and my order never arrived.",
    "The product broke on the second day of use, a complete disappointment.",
    "Awful support, nobody answers messages or the phone.",
    "Not worth the price at all, the quality is way below what they advertise.",
    "They charged me twice and still haven't refunded my money, total scam.",

    "The product is great but the shipping took forever.",
    "Oh sure, waiting 3 weeks for a broken item is totally fine.",
    "I received the package today."
]

print("Cargando modelo...")
classifier = pipeline("text-classification", model=MODELO_PATH, tokenizer=MODELO_PATH)

print("\nResultados:")
print("-" * 55)
for frase in FRASES:
    resultado = classifier(frase)[0]
    label = resultado["label"]
    confianza = f"{resultado['score'] * 100:.1f}%"
    emoji = "🟢" if label == "positivo" else "🔴"
    print(f"{emoji} {confianza:>7} | {frase}")
print("-" * 55)

'''
Resultados:
-------------------------------------------------------
🟢  100.0% | This movie was absolutely wonderful!
🔴   98.5% | I hated every single minute of it.
🟢   65.4% | It was okay, nothing special.
🔴   99.9% | The acting was decent but the plot was terrible.
🟢   99.2% | I would definitely recommend this to everyone!
🟢   99.3% | This product exceeded all my expectations, I highly recommend it
🟢   95.8% | Excellent customer service, they solved my problem within minutes.
🟢  100.0% | The quality is incredible for the price, very satisfied with my purchase.
🟢   99.8% | I loved the experience, I would definitely shop here again.
🟢   99.6% | The shipping was super fast and the product arrived in perfect condition.
🔴   99.7% | Terrible service, I waited two weeks and my order never arrived.
🔴  100.0% | The product broke on the second day of use, a complete disappointment.
🔴   99.9% | Awful support, nobody answers messages or the phone.
🔴   99.5% | Not worth the price at all, the quality is way below what they advertise.
🔴   97.2% | They charged me twice and still haven't refunded my money, total scam.
🔴   72.3% | The product is great but the shipping took forever.
🟢   95.4% | Oh sure, waiting 3 weeks for a broken item is totally fine.
🟢   97.1% | I received the package today.
-------------------------------------------------------
'''