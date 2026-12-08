FROM node:22.23.5-alpine AS deps

WORKDIR /app

COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm \
    npm ci --no-audit --no-fund


FROM deps AS dev

RUN mkdir -p /app/node_modules/.vite && chown -R node:node /app/node_modules
COPY --chown=node:node . .

USER node

EXPOSE 5173

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["wget", "-qO-", "http://127.0.0.1:5173/"]

CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", "5173"]


FROM deps AS build

COPY . .
RUN npm run build


FROM nginxinc/nginx-unprivileged:1.27-alpine AS prod

LABEL org.opencontainers.image.title="documind-frontend" \
      org.opencontainers.image.description="DocuMind React/Vite web UI"

COPY --chown=nginx:nginx nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build --chown=nginx:nginx /app/dist /usr/share/nginx/html

EXPOSE 8080

STOPSIGNAL SIGQUIT

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["wget", "-qO-", "http://127.0.0.1:8080/"]

CMD ["nginx", "-g", "daemon off;"]
