FROM node:22.22.0-alpine

WORKDIR /frontend

COPY package*.json ./

RUN npm ci

COPY index.html vite.config.js postcss.config.js tailwind.config.js ./
COPY src/ src/


EXPOSE 5173

CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
