import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import {
  ChangeSettingsRequestT,
  DataFeedMessage,
  DataFeedMessageHeaderT,
  MessageBundle,
  MessageBundleT,
  PubSubHeaderT,
  PubSubUnion,
  RpcMessage,
  RpcMessageHeaderT,
} from 'solarxr-protocol';

import { Builder, ByteBuffer } from 'flatbuffers';
import { useInterval, useTimeout } from './timeout';
import { log } from '@/utils/logging';

export interface WebSocketApi {
  isConnected: boolean;
  isFirstConnection: boolean;
  timedOut: boolean;
  reconnect: () => void;
  useRPCPacket: <T>(type: RpcMessage, callback: (packet: T) => void) => void;
  useDataFeedPacket: <T>(type: DataFeedMessage, callback: (packet: T) => void) => void;
  sendRPCPacket: (type: RpcMessage, data: RPCPacketType) => void;
  sendDataFeedPacket: (type: DataFeedMessage, data: DataFeedPacketType) => void;
  usePubSubPacket: <T>(type: PubSubUnion, callback: (packet: T) => void) => void;
  sendPubSubPacket: (type: PubSubUnion, data: PubSubPacketType) => void;
}

export const WebSocketApiContext = createContext<WebSocketApi>(undefined as never);

export type RPCPacketType = RpcMessageHeaderT['message'];
export type PubSubPacketType = PubSubHeaderT['u'];
export type DataFeedPacketType = DataFeedMessageHeaderT['message'];
// export type OutboundPacketType = OutboundPacketT['packet'];

export function useProvideWebsocketApi(): WebSocketApi {
  const rpcPacketCounterRef = useRef<number>(0);
  const webSocketRef = useRef<WebSocket | null>(null);
  const rpclistenerRef = useRef<EventTarget>(new EventTarget());
  const pubsublistenerRef = useRef<EventTarget>(new EventTarget());
  const datafeedlistenerRef = useRef<EventTarget>(new EventTarget());
  const [isFirstConnection, setFirstConnection] = useState(true);
  const [timedOut, setTimedOut] = useState(false);
  const [isConnected, setConnected] = useState(false);

  const { targetIp, targetPort } = useMemo(() => {
    const urlParams = new URLSearchParams(window.location.search);
    return {
      targetIp: urlParams.get('ip') ?? 'localhost',
      targetPort: urlParams.get('port') ?? '21110',
    };
  }, []);

  const onConnected = useCallback(() => {
    if (!webSocketRef.current) return;
    setFirstConnection(false);
    setTimedOut(false);
    setConnected(true);
  }, []);

  const onConnectionClose = useCallback(() => {
    setConnected(false);
    rpcPacketCounterRef.current = 0;
  }, []);

  const dispatchMessageBuffer = useCallback((buffer: ArrayBuffer) => {
    const fbb = new ByteBuffer(new Uint8Array(buffer));

    const message = MessageBundle.getRootAsMessageBundle(fbb).unpack();

    message.rpcMsgs.forEach((rpcHeader) => {
      rpclistenerRef.current?.dispatchEvent(
        new CustomEvent(RpcMessage[rpcHeader.messageType], {
          detail: rpcHeader.message,
        })
      );
    });

    message.dataFeedMsgs.forEach((datafeedHeader) => {
      datafeedlistenerRef.current?.dispatchEvent(
        new CustomEvent(DataFeedMessage[datafeedHeader.messageType], {
          detail: datafeedHeader.message,
        })
      );
    });

    message.pubSubMsgs.forEach((pubSubHeader) => {
      pubsublistenerRef.current?.dispatchEvent(
        new CustomEvent(PubSubUnion[pubSubHeader.uType], {
          detail: pubSubHeader.u,
        })
      );
    });
  }, []);

  const onMessage = useCallback(
    async (event: { data: ArrayBuffer | Blob }) => {
      if (event.data instanceof ArrayBuffer) {
        dispatchMessageBuffer(event.data);
        return;
      }
      if (!event.data?.arrayBuffer) return;
      const buffer = await event.data.arrayBuffer();
      dispatchMessageBuffer(buffer);
    },
    [dispatchMessageBuffer]
  );

  const sendRPCPacket = useCallback((type: RpcMessage, data: RPCPacketType): void => {
    if (webSocketRef?.current?.readyState !== WebSocket.OPEN) return;
    const fbb = new Builder(1);

    const message = new MessageBundleT();

    const rpcHeader = new RpcMessageHeaderT();
    rpcHeader.messageType = type;
    rpcHeader.message = data;

    message.rpcMsgs = [rpcHeader];
    const tap =
      type === RpcMessage.ChangeSettingsRequest &&
      data instanceof ChangeSettingsRequestT
        ? data.tapDetectionSettings
        : null;
    const prevTapPack = tap ? tap.pack : null;
    if (tap && prevTapPack) {
      // Force defaults on TapDetectionSettings only so an explicit 0.0 s yawResetDelay
      // is written into the FlatBuffers vtable instead of omitted.
      tap.pack = (builder: Builder) => {
        builder.forceDefaults(true);
        try {
          return prevTapPack.call(tap, builder);
        } finally {
          builder.forceDefaults(false);
        }
      };
    }
    try {
      fbb.finish(message.pack(fbb));
    } finally {
      if (tap && prevTapPack) {
        tap.pack = prevTapPack;
      }
    }

    webSocketRef.current.send(fbb.asUint8Array());

    rpcPacketCounterRef.current++;
  }, []);

  const sendDataFeedPacket = useCallback(
    (type: DataFeedMessage, data: DataFeedPacketType): void => {
      if (webSocketRef?.current?.readyState !== WebSocket.OPEN) return;
      const fbb = new Builder(1);

      const message = new MessageBundleT();

      const datafeedHeader = new DataFeedMessageHeaderT();
      datafeedHeader.messageType = type;
      datafeedHeader.message = data;

      message.dataFeedMsgs = [datafeedHeader];
      fbb.finish(message.pack(fbb));

      webSocketRef.current.send(fbb.asUint8Array());
    },
    []
  );

  const sendPubSubPacket = useCallback(
    (type: PubSubUnion, data: PubSubPacketType): void => {
      if (webSocketRef?.current?.readyState !== WebSocket.OPEN) return;
      const fbb = new Builder(1);

      const message = new MessageBundleT();

      const pubSubHeader = new PubSubHeaderT();
      pubSubHeader.uType = type;
      pubSubHeader.u = data;

      message.pubSubMsgs = [pubSubHeader];
      fbb.finish(message.pack(fbb));

      webSocketRef.current.send(fbb.asUint8Array());
    },
    []
  );

  const connect = useCallback(() => {
    const ws = new WebSocket(`ws://${targetIp}:${targetPort}`);
    // SHARK: Receive ArrayBuffer directly to avoid per-packet Blob + async arrayBuffer() churn
    ws.binaryType = 'arraybuffer';
    webSocketRef.current = ws;

    // Connection opened
    ws.addEventListener('open', onConnected);
    ws.addEventListener('close', onConnectionClose);
    ws.addEventListener('message', onMessage);
  }, [targetIp, targetPort, onConnected, onConnectionClose, onMessage]);

  const disconnect = useCallback(() => {
    const ws = webSocketRef.current;
    if (!ws) return;

    ws.removeEventListener('open', onConnected);
    ws.removeEventListener('close', onConnectionClose);
    ws.removeEventListener('message', onMessage);
    ws.close();
    webSocketRef.current = null;
    setConnected(false);
  }, [onConnected, onConnectionClose, onMessage]);

  const reconnect = useCallback(() => {
    disconnect();
    connect();
  }, [disconnect, connect]);

  useInterval(() => {
    if (webSocketRef.current && !isConnected) {
      log('Attempting to reconnect');
      reconnect();
    }
  }, 3000);

  useTimeout(() => {
    if (!isConnected && isFirstConnection) {
      setTimedOut(true);
    }
  }, 10_000); // Show the user that the server timed out if no connection after 10s

  useEffect(() => {
    connect();
    return () => {
      disconnect();
    };
  }, []);

  const useDataFeedPacket = useCallback(
    <T>(type: DataFeedMessage, callback: (packet: T) => void) => {
      const cbRef = useRef(callback);
      cbRef.current = callback;
      useEffect(() => {
        const onEvent = (event: CustomEventInit) => {
          cbRef.current(event.detail);
        };
        const target = datafeedlistenerRef.current;
        target.addEventListener(DataFeedMessage[type], onEvent);
        return () => {
          target.removeEventListener(DataFeedMessage[type], onEvent);
        };
      }, [type]);
    },
    []
  );

  const useRPCPacket = useCallback(
    <T>(type: RpcMessage, callback: (packet: T) => void) => {
      const cbRef = useRef(callback);
      cbRef.current = callback;
      useEffect(() => {
        const onEvent = (event: CustomEventInit) => {
          cbRef.current(event.detail);
        };
        const target = rpclistenerRef.current;
        target.addEventListener(RpcMessage[type], onEvent);
        return () => {
          target.removeEventListener(RpcMessage[type], onEvent);
        };
      }, [type]);
    },
    []
  );

  const usePubSubPacket = useCallback(
    <T>(type: PubSubUnion, callback: (packet: T) => void) => {
      const cbRef = useRef(callback);
      cbRef.current = callback;
      useEffect(() => {
        const onEvent = (event: CustomEventInit) => {
          cbRef.current(event.detail);
        };
        const target = pubsublistenerRef.current;
        target.addEventListener(PubSubUnion[type], onEvent);
        return () => {
          target.removeEventListener(PubSubUnion[type], onEvent);
        };
      }, [type]);
    },
    []
  );

  return useMemo(
    () => ({
      isConnected,
      isFirstConnection,
      timedOut,
      reconnect,
      useDataFeedPacket,
      useRPCPacket,
      usePubSubPacket,
      sendRPCPacket,
      sendDataFeedPacket,
      sendPubSubPacket,
    }),
    [
      isConnected,
      isFirstConnection,
      timedOut,
      reconnect,
      useDataFeedPacket,
      useRPCPacket,
      usePubSubPacket,
      sendRPCPacket,
      sendDataFeedPacket,
      sendPubSubPacket,
    ]
  );
}

export function useWebsocketAPI(): WebSocketApi {
  const context = useContext<WebSocketApi>(WebSocketApiContext);
  if (!context) {
    throw new Error('useWebsocketAPI must be within a WebSocketApi Provider');
  }
  return context;
}
