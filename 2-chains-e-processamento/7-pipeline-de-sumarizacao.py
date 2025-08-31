from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()

# Trecho do livro "Dom Casmurro" de Machado de Assis
long_text = """
Uma noite destas, vindo da cidade para o Engenho Novo, encontrei no trem da Central um rapaz aqui do bairro, que eu conheço de vista e de chapéu. Cumprimentou-me, sentou-se ao pé de mim, falou da lua e dos ministros, e acabou recitando-me versos. A viagem era curta, e os versos pode ser que não fossem inteiramente maus. Sucedeu, porém, que, como eu estava cansado, fechei os olhos três ou quatro vezes; tanto bastou para que ele interrompesse a leitura e metesse os versos no bolso.

— Continue, disse eu acordando.

— Já acabei, murmurou ele.

E a conversa entrou a ser lacunosa. Pouco depois, descemos; ele foi para o lado da Rua do Matoso, e eu segui pela do Engenho Novo. Creio que ainda trocamos duas ou três palavras, mas não tenho certeza. O que sei é que, chegando a casa, deitei-me logo e sonhei com o rapaz. Sonhei que ele me pedia para escrever um livro, e que esse livro devia contar a minha vida.

— Mas minha vida não tem nada de extraordinário, respondi eu.

— Não faz mal, replicou ele; conte o que se lembrar. A vida de cada um de nós é uma história escrita por linhas tortas, e vale a pena ser lida.

Acordei com o sol batendo-me no rosto. Fiquei a pensar no sonho, sorri, e depois veio-me a ideia de que, em verdade, nada perderia em tentar. Se não conseguisse agradar aos outros, ao menos teria o gosto de me recordar. E, como disse um antigo filósofo, recordar é viver.

Começo pois sem ordem nem método; as reminiscências virão à medida que se forem lembrando. Não se espante o leitor das minhas digressões; é que não posso andar muito tempo sem sair do caminho. Aliás, esta mesma narração é uma digressão; não se destina a outra coisa.

O meu desejo é atar as duas pontas da vida, e restaurar na velhice a adolescência. Pois, se consegui o intento, sairá um livro engraçado; se não, sair-me-á um livro triste. Ambas as coisas são próprias da humanidade, que é feita de lágrimas e de risos, e que ora ri, ora chora, ora mistura tudo.

O que se há de dizer é que, se este livro for lido, há de ser pelas pessoas curiosas, pelas moças sentimentais e pelos homens de espírito; não o escrevo para os outros. Para esses, há os jornais políticos e as novelas de folhetim. A minha história é simples, não tem lances de grande efeito, nem cenas terríveis. Há nela talvez algumas lágrimas, talvez alguns sorrisos; nada mais.

Comecemos pelo princípio. Nasci em 20 de outubro de 1839, numa casa da Rua de Matacavalos. Meu pai era funcionário público; minha mãe, uma senhora de casa, como então se dizia. A nossa casa tinha um quintal grande, cheio de árvores, onde passei boa parte da infância. Era um mundo para mim, com os seus cantos e sombras, com os seus pássaros e insetos. Ali brinquei, ali sonhei, ali comecei a imaginar o que seria a vida.

Mas não devo antecipar. A infância é um vasto terreno, e se me perco em minúcias, nunca sairei dela. Direi apenas que fui um menino como os outros: curioso, inquieto, amigo de histórias e de brinquedos. E que tive uma vizinha, Capitu, que mais tarde havia de ser a figura principal da minha vida.

Capitu não era bonita como as moças dos romances, mas tinha uns olhos de ressaca, como mais tarde lhe chamei, que me prendiam de um jeito estranho. Olhos que pareciam trazer dentro de si um mar revolto, que convidavam e ameaçavam ao mesmo tempo. Era minha companheira de brincadeiras, de segredos, de travessuras. Crescemos juntos, quase como irmãos, mas não éramos irmãos, e isso fez toda a diferença.

A amizade infantil foi-se transformando em algo mais, em um sentimento difuso, que não sabia ainda chamar de amor. Eu tinha ciúmes quando ela falava com outros meninos, e me alegrava quando me buscava para brincar. Era um laço invisível, que se apertava a cada dia, e que eu só compreendi melhor mais tarde.

Minha mãe, boa senhora, sonhava em ver-me padre. Era desejo dela, reforçado por uma promessa que fizera em tempos de dificuldade. E eu, menino obediente, fui levado a aceitar essa ideia. Comecei a estudar latim, a frequentar o seminário, e tudo parecia caminhar para esse destino. Mas Capitu estava lá, e o mundo também, com suas seduções e suas promessas, e dentro de mim crescia a dúvida.

Quantas vezes, nas tardes silenciosas, eu a via na janela, com o cabelo solto, e pensava que não podia ser padre. Quantas vezes, ao ouvir-lhe a voz, sentia que havia outra vocação me chamando, mais forte que todas as lições de moral e religião. Minha mãe insistia, meu pai aprovava, mas o coração seguia por outra estrada.

Assim foi que, aos poucos, fui me dividindo entre o dever e o desejo. E, no fundo, já sabia que um dia teria de escolher. O tempo passou, a adolescência chegou, e com ela vieram as primeiras grandes inquietações da alma. A casa, o quintal, a rua de Matacavalos, tudo parecia pequeno diante da grandeza do sentimento que nascia em mim.

E Capitu? Capitu crescia, e com ela cresciam também seus modos, sua astúcia, sua vivacidade. Era menina e já mulher. Sabia disfarçar, sabia enganar, sabia conduzir. Eu, perdido entre os meus escrúpulos de seminarista e os impulsos de rapaz, não percebia ainda tudo o que ela era. Via apenas os olhos, os tais olhos de ressaca, que me arrastavam para dentro deles como se fossem um oceano.

Assim se passaram os anos de juventude, entre livros e olhares, entre rezas e sorrisos. Até que chegou o momento decisivo: continuar no seminário ou voltar à vida comum. Minha mãe ainda queria o padre; Capitu queria o homem. E eu, dividido, não sabia bem o que queria. O destino, porém, já estava escrito, e cabia apenas a mim cumpri-lo.
"""

splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=70)
parts = splitter.create_documents([long_text])

llm = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0)

# LCEL map stage: summarize each chunk
map_prompt = PromptTemplate.from_template("Resuma o seguinte texto em português:\n{context}")
map_chain = map_prompt | llm | StrOutputParser()

prepare_map_inputs = RunnableLambda(lambda docs: [{"context": doc.page_content} for doc in docs])
map_stage = prepare_map_inputs | map_chain.map()

# LCEL reduce stage: combine the summaries into a final summary
reduce_prompt = PromptTemplate.from_template("Resuma os seguintes textos em português:\n{summaries}")
reduce_chain = reduce_prompt | llm | StrOutputParser()

prepare_reduce_inputs = RunnableLambda(lambda summaries: {"summaries": "\n".join(summaries)})
pipeline = map_stage | prepare_reduce_inputs | reduce_chain

result = pipeline.invoke(parts)
print(result)