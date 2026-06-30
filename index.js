import 'dotenv/config';
import * as z from 'zod';
import { tool } from '@langchain/core/tools';
import { ChatOpenRouter } from '@langchain/openrouter';
import { HumanMessage} from '@langchain/core/messages';



// tool 1: fetch a dad joke from icanhazdadjoke.com 
const getDadJoke = tool(
    async (_, config) => {
        if (config?.writer) config.writer(`Dad fetching a joke...\n`);
		
		const url_dad = 'https://icanhazdadjoke.com/'
        const res = await fetch(url_dad, {headers: { Accept: 'application/json' },});
        const data = await res.json();

        if (config?.writer) config.writer(`Joke retrieved \n`);

        return data.joke;
    },
    {
        name: 'get_dad_joke',
        description: 'Fetches a random dad joke.',
        schema: z.object({}),
    }
);

// tool 2: "pair" a joke with a wine based on randomness for the most absuradity
const pairWithWine = tool(
    async ({ joke }, config) => {
        if (config?.writer) config.writer(`Analyzing joke for wine pairing...\n`);

        const wines = [
            'generate a random wine, nothing fits with any of these choices',
            'too much wine',
            'aged fine 1000$ wine',
            'Chardonnay like the sausage',
            'a cheap 10$ wine',
			'generate a nonexistent wine',
        ];

        const wine = wines[Math.floor(Math.random() * wines.length)];
        
        if (config?.writer) config.writer(`Pairing selected.\n`);

        return `Pairing: ${wine}`;
    },
    {
        name: 'pair_with_wine',
        description: 'given a dad joke, recommends a wine pairing based on its characteristics and or generate the wine that would.',
        schema: z.object({
            joke: z.string().describe('the dad joke text to pair with a wine'),
        }),
    }
);

// tool map
const tools = [getDadJoke, pairWithWine];
const toolMap = Object.fromEntries(tools.map(t => [t.name, t]));

const model = new ChatOpenRouter({
    model: "cohere/north-mini-code:free",
    apiKey: process.env.OPENROUTER_API_KEY,
});
const modelWithTools = model.bindTools(tools);

const messages = [new HumanMessage('get me a dad joke and then recommend a wine pairing for it. Present it like a sommelier introducing a fine dining course.'),];

let response = await modelWithTools.invoke(messages);

while (response.tool_calls && response.tool_calls.length > 0) {
    messages.push(response);  // add AI's tool-call message to history
    console.log(response.content);

    // --- Execute the tool call(s) the model requested ---	
    for (const toolCall of response.tool_calls) {
        const selectedTool = toolMap[toolCall.name];
        if (!selectedTool) throw new Error(`Unknown tool: ${toolCall.name}`);
        const toolMessage = await selectedTool.invoke(toolCall);
        messages.push(toolMessage);
    }

    // --- Send the tool result back to get the final answer ---
    response = await modelWithTools.invoke(messages);
}

// --- Stream the final response ---
const stream = await modelWithTools.streamEvents(messages, { version: 'v2' });

process.stdout.write('\nFinal answer: ');
for await (const event of stream) {
    if (event.event === 'on_chat_model_stream') {
        const chunk = event.data?.chunk?.content;
        if (chunk) process.stdout.write(chunk);
    }
}
console.log('\n');