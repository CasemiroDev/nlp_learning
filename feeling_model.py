from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

corpus_train = [
    "Estou ansioso com o resultado da prova",
    "Sinto muita ansiedade antes da entrevista",
    "Não consigo parar de pensar no que pode dar errado",
    "Meu coração acelera toda vez que penso nisso",
    "Fico nervoso só de imaginar a situação",
    "Estou preocupado com o futuro",
    "Ansiedade toma conta de mim",
    "Não consigo relaxar por causa disso",
    "Sinto frio na barriga de ansiedade",
    "Não sei como vou lidar com isso",
    "Meu corpo reage à ansiedade",
    "Estou inquieto e preocupado",
    "A mente não para de pensar nos problemas",
    "Sinto tensão no peito",
    "Estou apreensivo com tudo que vem pela frente",
    "Sinto um nó na garganta",
    "A ansiedade me deixa sem foco",
    "Estou preocupado com cada detalhe",
    "Não consigo dormir por causa da ansiedade",
    "Fico tenso só de lembrar do que vai acontecer",
    "Tenho medo do escuro",
    "Sinto medo de não conseguir dar conta",
    "Tenho receio do que pode acontecer",
    "Estou apavorado com a situação",
    "O medo me paralisa",
    "Não consigo enfrentar minha insegurança",
    "Sinto pavor ao pensar nisso",
    "Tenho medo de fracassar",
    "O medo me impede de agir",
    "Estou assustado com os acontecimentos",
    "Sinto temor do futuro",
    "Estou com medo de tomar decisões erradas",
    "O medo domina meus pensamentos",
    "Estou receoso do resultado",
    "Sinto medo de errar",
    "Estou assustado com a possibilidade",
    "O medo me deixa em alerta",
    "Tenho medo de decepcionar alguém",
    "Sinto medo do desconhecido",
    "Estou temeroso com essa situação",
    "Estou muito feliz hoje",
    "Sinto alegria por tudo que aconteceu",
    "Que dia maravilhoso, estou contente",
    "Sinto-me realizado e satisfeito",
    "Estou radiante de felicidade",
    "Que momento incrível, estou feliz",
    "Sinto muita gratidão",
    "Estou sorrindo sem parar",
    "Estou de bom humor hoje",
    "Sinto alegria por estar com meus amigos",
    "Que notícia maravilhosa, estou animado",
    "Estou contente com meu progresso",
    "Sinto felicidade plena",
    "Hoje me sinto muito alegre",
    "Estou muito satisfeito com os resultados",
    "Sinto alegria interior",
    "Que felicidade estar aqui",
    "Estou animado com as novidades",
    "Sinto-me motivado e feliz",
    "Estou contente com tudo que conquistei",
    "Hoje é um dia comum",
    "Nada de especial aconteceu",
    "Acordei e fiz minhas tarefas normalmente",
    "Dia tranquilo, sem emoções fortes",
    "Fiz minhas atividades cotidianas",
    "Nada novo para relatar",
    "Dia calmo e rotineiro",
    "A vida segue como sempre",
    "Nada de extraordinário aconteceu",
    "Rotina normal, sem surpresas",
    "Tudo segue sem mudanças",
    "Dia estável e tranquilo",
    "Fiz o que precisava sem problemas",
    "Dia normal, sem grandes acontecimentos",
    "Nada fora do comum ocorreu",
    "Atividades diárias sem novidade",
    "Tudo dentro do esperado",
    "Dia rotineiro, sem emoções fortes",
    "Nada especial para contar",
    "Fiz minha rotina normalmente",
    "Estou receoso com a decisão que tenho que tomar",
    "Não sei se estou pronto para isso",
    "Sinto-me inseguro com os próximos passos",
    "Estou cauteloso e preocupado",
    "Tenho dúvidas sobre o que vai acontecer",
    "Sinto incerteza com a situação",
    "Estou hesitante sobre minhas escolhas",
    "Não tenho certeza se é o momento certo",
    "Estou receoso de me comprometer",
    "Sinto desconfiança em relação ao resultado",
    "Estou inseguro sobre minha performance",
    "Tenho receio de me decepcionar",
    "Sinto-me apreensivo com as decisões",
    "Estou hesitando em agir",
    "Não sei se posso confiar completamente",
    "Sinto-me receoso do que pode vir",
    "Estou cauteloso com cada passo",
    "Tenho dúvida sobre o futuro",
    "Sinto incerteza constante",
    "Estou preocupado e receoso"
]

# Rótulos correspondentes
rotulus = (
    ['ansioso']*20 +
    ['medo']*20 +
    ['felicidade']*20 +
    ['neutro']*20 +
    ['receioso']*20
)
encoder = LabelEncoder()
y = encoder.fit_transform(rotulus)

vetorizer = TfidfVectorizer()
X = vetorizer.fit_transform(corpus_train)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LogisticRegression()
model.fit(X_train,y_train)

predicoes1 = model.predict(X_test)
print(predicoes1)

new_corpus = [input("Digite o que está acontecendo com você, seus sentimentos, pode se abrir... ")]

new_X = vetorizer.transform(new_corpus)

predicoes2 = model.predict(new_X)
predicoes2_nomes = encoder.inverse_transform(predicoes2)
print("Sentimento Previsto:", predicoes2_nomes[0])